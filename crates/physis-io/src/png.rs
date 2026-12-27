//! A minimal RGBA PNG encoder with no external dependencies.
//!
//! The encoder writes the eight-byte signature, `IHDR` (8-bit, colour type 6,
//! no interlacing), `IDAT` chunks holding a zlib stream of *stored* deflate
//! blocks, and `IEND`. Stored blocks mean the deflate layer is a length-prefixed
//! copy: no Huffman tables, no match finder, and the bytes are trivially
//! checkable. That trades roughly 0.02 % of file size for a few dozen lines of
//! code, which is the right trade for field snapshots.
//!
//! Every scanline carries filter byte `0` (none) because the bytes are already
//! the image; filtering would only help a real compressor, and there is none.

use std::fs;
use std::io;
use std::path::Path;

/// An 8-bit RGBA raster, row-major from the top row down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl RgbaImage {
    /// A transparent black image of `width × height`.
    ///
    /// # Errors
    ///
    /// Rejects a zero dimension or an image too large to address.
    pub fn new(width: u32, height: u32) -> Result<Self, PngError> {
        let len = Self::checked_len(width, height)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(len)
            .map_err(|_| PngError::TooLarge)?;
        pixels.resize(len, 0);
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Wraps an existing RGBA buffer.
    ///
    /// # Errors
    ///
    /// Rejects a buffer whose length is not `width * height * 4`.
    pub fn from_rgba(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, PngError> {
        let expected = Self::checked_len(width, height)?;
        if pixels.len() != expected {
            return Err(PngError::WrongLength {
                expected,
                got: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Pixel width.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Pixel height.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Raw RGBA bytes, row-major.
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Colour of pixel `(x, y)`, counted from the top-left corner.
    ///
    /// # Panics
    ///
    /// Panics if either coordinate is out of bounds.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let start = self.pixel_offset(x, y);
        let mut out = [0u8; 4];
        out.copy_from_slice(&self.pixels[start..start + 4]);
        out
    }

    /// Sets the colour of pixel `(x, y)`.
    ///
    /// # Panics
    ///
    /// Panics if either coordinate is out of bounds.
    pub fn set(&mut self, x: u32, y: u32, color: [u8; 4]) {
        let start = self.pixel_offset(x, y);
        self.pixels[start..start + 4].copy_from_slice(&color);
    }

    fn pixel_offset(&self, x: u32, y: u32) -> usize {
        assert!(x < self.width && y < self.height, "pixel out of bounds");
        ((y as usize * self.width as usize) + x as usize) * 4
    }

    fn checked_len(width: u32, height: u32) -> Result<usize, PngError> {
        if width == 0 || height == 0 {
            return Err(PngError::Empty);
        }
        // PNG dimensions are 31-bit. This also bounds the byte count below 2^64.
        if width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err(PngError::TooLarge);
        }
        let bytes = u64::from(width) * u64::from(height) * 4;
        if bytes > isize::MAX as u64 {
            return Err(PngError::TooLarge);
        }
        Ok(bytes as usize)
    }
}

/// Why an image could not be built or written.
#[derive(Debug)]
pub enum PngError {
    /// One dimension is zero.
    Empty,
    /// The raster exceeds PNG or memory limits.
    TooLarge,
    /// A supplied buffer has the wrong size.
    WrongLength {
        /// Bytes the dimensions need.
        expected: usize,
        /// Bytes supplied.
        got: usize,
    },
}

impl std::fmt::Display for PngError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PngError::Empty => write!(f, "a PNG needs a positive width and height"),
            PngError::TooLarge => write!(f, "image dimensions exceed PNG or memory limits"),
            PngError::WrongLength { expected, got } => {
                write!(f, "expected {expected} RGBA bytes, got {got}")
            }
        }
    }
}

impl std::error::Error for PngError {}

/// Encodes `image` as a PNG.
pub fn encode_png(image: &RgbaImage) -> Vec<u8> {
    let stride = image.width as usize * 4;
    let mut raw = Vec::with_capacity((stride + 1) * image.height as usize);
    for row in image.pixels.chunks_exact(stride) {
        raw.push(0);
        raw.extend_from_slice(row);
    }

    let mut out = Vec::new();
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&image.width.to_be_bytes());
    ihdr.extend_from_slice(&image.height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);

    for data in zlib_stored(&raw).chunks(i32::MAX as usize) {
        chunk(&mut out, b"IDAT", data);
    }
    chunk(&mut out, b"IEND", &[]);
    out
}

/// Writes `image` to `path` as a PNG.
///
/// # Errors
///
/// Propagates the filesystem error.
pub fn write_png(image: &RgbaImage, path: impl AsRef<Path>) -> io::Result<()> {
    fs::write(path, encode_png(image))
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(kind, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// zlib stream of stored deflate blocks: `0x78 0x01` header, then
/// `BFINAL/LEN/NLEN/data` blocks of at most 65535 bytes, then Adler-32.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 6);
    out.push(0x78);
    out.push(0x01);
    let mut offset = 0;
    loop {
        let len = (raw.len() - offset).min(65535);
        let last = offset + len == raw.len();
        out.push(u8::from(last));
        let len = len as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(&raw[offset..offset + len as usize]);
        offset += len as usize;
        if last {
            break;
        }
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn crc32(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for byte in kind.iter().chain(data) {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let (mut a, mut b) = (1u32, 0u32);
    for byte in data {
        a = (a + u32::from(*byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

#[cfg(test)]
mod tests {
    use super::{PngError, RgbaImage, adler32, crc32, encode_png};

    fn sample() -> RgbaImage {
        let mut image = RgbaImage::new(3, 2).unwrap();
        for y in 0..2 {
            for x in 0..3 {
                image.set(x, y, [(x * 40) as u8, (y * 100) as u8, 7, 255]);
            }
        }
        image
    }

    fn be32(bytes: &[u8]) -> u32 {
        u32::from_be_bytes(bytes.try_into().unwrap())
    }

    fn chunks(png: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
        let mut out = Vec::new();
        let mut at = 8;
        while at < png.len() {
            let len = be32(&png[at..at + 4]) as usize;
            let kind = png[at + 4..at + 8].to_vec();
            let data = png[at + 8..at + 8 + len].to_vec();
            let stored = be32(&png[at + 8 + len..at + 12 + len]);
            let kind_array: [u8; 4] = kind.clone().try_into().unwrap();
            assert_eq!(stored, crc32(&kind_array, &data), "CRC of {:?}", kind);
            out.push((kind, data));
            at += 12 + len;
        }
        out
    }

    /// Decodes the stored-block zlib stream and returns the filtered rows.
    fn decode_zlib(stream: &[u8]) -> Vec<u8> {
        assert_eq!(stream[0], 0x78);
        let header = u16::from_be_bytes([stream[0], stream[1]]);
        assert_eq!(header % 31, 0, "zlib FCHECK failed");
        let mut out = Vec::new();
        let mut at = 2;
        loop {
            let flags = stream[at];
            assert_eq!(flags & 0b1110_0000, 0, "only stored blocks expected");
            let len = u16::from_le_bytes([stream[at + 1], stream[at + 2]]);
            let nlen = u16::from_le_bytes([stream[at + 3], stream[at + 4]]);
            assert_eq!(len ^ nlen, 0xFFFF, "LEN/NLEN complement broken");
            at += 5;
            out.extend_from_slice(&stream[at..at + len as usize]);
            at += len as usize;
            if flags & 1 == 1 {
                break;
            }
        }
        assert_eq!(
            be32(&stream[at..at + 4]),
            adler32(&out),
            "Adler-32 mismatch"
        );
        assert_eq!(at + 4, stream.len(), "trailing bytes after the zlib stream");
        out
    }

    #[test]
    fn checksums_match_known_values() {
        assert_eq!(crc32(b"IEND", &[]), 0xAE42_6082);
        assert_eq!(crc32(b"1234", b"56789"), 0xCBF4_3926);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn png_structure_and_pixels_decode_back() {
        let image = sample();
        let png = encode_png(&image);
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

        let parts = chunks(&png);
        let kinds: Vec<&[u8]> = parts.iter().map(|(kind, _)| kind.as_slice()).collect();
        assert_eq!(kinds, vec![&b"IHDR"[..], &b"IDAT"[..], &b"IEND"[..]]);

        let ihdr = &parts[0].1;
        assert_eq!(be32(&ihdr[..4]), 3);
        assert_eq!(be32(&ihdr[4..8]), 2);
        assert_eq!(&ihdr[8..], &[8, 6, 0, 0, 0]);

        let rows = decode_zlib(&parts[1].1);
        assert_eq!(rows.len(), 2 * (1 + 3 * 4));
        for (y, row) in rows.chunks_exact(1 + 3 * 4).enumerate() {
            assert_eq!(row[0], 0, "filter byte");
            for (x, px) in row[1..].chunks_exact(4).enumerate() {
                assert_eq!(px, image.pixel(x as u32, y as u32));
            }
        }
    }

    #[test]
    fn payload_larger_than_one_block_splits_correctly() {
        let width = 200;
        let height = 150;
        let image = RgbaImage::new(width, height).unwrap();
        let parts = chunks(&encode_png(&image));
        let rows = decode_zlib(&parts[1].1);
        assert_eq!(rows.len(), (width as usize * 4 + 1) * height as usize);
        assert!(rows.iter().all(|byte| *byte == 0));
    }

    #[test]
    #[should_panic(expected = "pixel out of bounds")]
    fn past_the_last_column_is_not_the_next_row() {
        RgbaImage::new(2, 2).unwrap().set(2, 0, [0; 4]);
    }

    #[test]
    fn bad_buffers_are_rejected() {
        assert!(matches!(
            RgbaImage::new(u32::MAX, u32::MAX),
            Err(PngError::TooLarge)
        ));
        assert!(matches!(
            RgbaImage::new(i32::MAX as u32, i32::MAX as u32),
            Err(PngError::TooLarge)
        ));
        assert!(matches!(
            RgbaImage::from_rgba(u32::MAX, 1, Vec::new()),
            Err(PngError::TooLarge)
        ));
        assert!(matches!(RgbaImage::new(0, 4), Err(PngError::Empty)));
        assert!(matches!(
            RgbaImage::from_rgba(2, 2, vec![0; 3]),
            Err(PngError::WrongLength { .. })
        ));
    }
}
