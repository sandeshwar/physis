# Initialize weather from a vertical profile

The [sounding example](../examples/simulation/sounding.phys) starts with
a horizontally uniform atmosphere. A shallow layer between 200 and 450 m
warms with height, a temperature inversion. The input is illustrative.
To try a different atmosphere, edit [sounding.csv](../examples/simulation/sounding.csv).

```sh
physis run examples/simulation/sounding.phys --csv slice.csv
physis simulate weather --profile examples/simulation/sounding.csv --volume --grid 12 --duration 30 --frames 3 --csv volume.csv
```

The profile path in an experiment is relative to its module. Direct CLI
paths are relative to the current directory. File contents are validated
when running. Supply a plain UTF-8 CSV with exactly these three columns.

```csv
height_m,temperature_K,humidity_fraction
0,296,0.80
200,294,0.85
450,295,0.65
800,292,0.55
1000,290,0.50
```

- Heights in metres above ground must increase strictly from zero through
  at least the domain top (1,000 m on the CLI).
- Temperature is in kelvin, from 240 to 330. The humidity column is the
  ratio of the vapour mixing ratio to the saturation mixing ratio, from
  zero to one. Supply 0.80 for 80% of saturation. The model allows up to
  0.1 kg of vapour per kg of dry air. With ice enabled, saturation below
  freezing is evaluated over ice.
- Use finite numbers with a decimal point where needed. Omit comments,
  blank rows, quoting and extra columns.
- A profile replaces the default smoke plume. The imported air starts
  without smoke, cloud or precipitation. Leave out `dry`, `humidity`,
  `temperature` and `lapse_rate` overrides. Uniform wind and surface
  forcing remain available.

Physis linearly interpolates temperature and humidity to each layer centre.
It integrates hydrostatic pressure through every measured segment, assuming
101,325 Pa at ground level and the dry air gas constant of 287.05 J/(kg K).
The solver caches those pressures for saturation calculations as the air
evolves. Pressure in this model is a fixed reference profile. This local
experiment omits regional forcing and cannot make a weather forecast.

Rust hosts can call `Atmosphere::from_profile_csv(cfg, text)` or
`Atmosphere3D::from_profile_csv(cfg, text)` and read the pressure levels
in Pa via `hydrostatic_pressures()`.
