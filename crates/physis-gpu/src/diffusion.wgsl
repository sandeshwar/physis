// Two ordered dispatches per time step, or three for a system whose fields
// feed back on each other. The last one writes the old solution in place
// because all spatial differences there read the previous stage only.
struct Params {
    shape: vec3<u32>,
    periodic: u32,
    one: f32,
    cells: u32,
    mask_offset: u32,
    // Three vectors per field (high and low diffusion and source parts,
    // then reaction range), followed by sparse reaction entries.
    rows: array<vec4<u32>>,
}
@group(0) @binding(0) var<storage, read> p: Params;
@group(0) @binding(1) var<storage, read> field: array<Ds>;
@group(0) @binding(2) var<storage, read_write> output: array<Ds>;
@group(0) @binding(3) var<storage, read> old: array<Ds>;

fn euler(i:u32) -> Ds {
    var faces = 63u;
    if p.mask_offset != 0u {
        let cell = i % p.cells;
        let words = p.rows[p.mask_offset + cell / 16u];
        faces = (words[(cell / 4u) % 4u] >> (8u * (cell % 4u))) & 255u;
        if faces == 0u { return Ds(0.0, 0.0); }
    }
    let center=field[i];
    let base=3u*(i/p.cells);
    let hi=bitcast<vec4<f32>>(p.rows[base]);
    let lo=bitcast<vec4<f32>>(p.rows[base+1u]);
    let edges=p.rows[base+2u];
    var change=Ds(hi.w,lo.w);
    for(var j=edges.x;j<edges.y;j++){
        let edge=p.rows[j];
        let coefficient=Ds(bitcast<f32>(edge.y),bitcast<f32>(edge.z));
        let incoming=field[edge.x*p.cells+i%p.cells];
        change=ds_add(change,ds_mul(coefficient,incoming),p.one);
    }
    var stride=1u;
    for (var axis=0u;axis<3u;axis++){
        let n=p.shape[axis];
        if n>1u {
            let j=(i/stride)%n;
            var l=i;
            var r=i;
            if j>0u {l-=stride;} else if p.periodic!=0u {l+=(n-1u)*stride;}
            if j+1u<n {r+=stride;} else if p.periodic!=0u {r-=(n-1u)*stride;}
            // Closed faces mirror the centre, giving zero normal flux.
            if (faces & (1u << (2u * axis))) == 0u { l=i; }
            if (faces & (2u << (2u * axis))) == 0u { r=i; }
            let jump=ds_add(ds_sub(field[l],center,p.one),ds_sub(field[r],center,p.one),p.one);
            change=ds_add(change,ds_mul(jump,Ds(hi[axis],lo[axis])),p.one);
            stride*=n;
        }
    }
    let result=ds_add(center,change,p.one);
    let pair=ds_two_sum(result.hi,result.lo,p.one);
    return Ds(pair.x,pair.y);
}

@compute @workgroup_size(128)
fn predict(@builtin(global_invocation_id) id: vec3<u32>) {
    let i=id.x+1048576u*id.y;
    if i<arrayLength(&field) {output[i]=euler(i);}
}

@compute @workgroup_size(128)
fn correct(@builtin(global_invocation_id) id: vec3<u32>) {
    let i=id.x+1048576u*id.y;
    if i<arrayLength(&field) {
        let sum=ds_add(output[i],euler(i),p.one);
        let pair=ds_two_sum(sum.hi,sum.lo,p.one);
        output[i]=Ds(0.5*pair.x,0.5*pair.y);
    }
}

// The middle stage of SSP-RK3: 3/4 old + 1/4 euler.
@compute @workgroup_size(128)
fn middle(@builtin(global_invocation_id) id: vec3<u32>) {
    let i=id.x+1048576u*id.y;
    if i<arrayLength(&field) {
        let change=ds_sub(euler(i),old[i],p.one);
        let sum=ds_add(old[i],Ds(0.25*change.hi,0.25*change.lo),p.one);
        let pair=ds_two_sum(sum.hi,sum.lo,p.one);
        output[i]=Ds(pair.x,pair.y);
    }
}

// The last stage of SSP-RK3: 1/3 old + 2/3 euler.
@compute @workgroup_size(128)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let i=id.x+1048576u*id.y;
    if i<arrayLength(&field) {
        let change=ds_sub(euler(i),output[i],p.one);
        let two_thirds=Ds(0.666666686534881591796875,-1.9868214962137642e-8);
        let sum=ds_add(output[i],ds_mul(two_thirds,change),p.one);
        let pair=ds_two_sum(sum.hi,sum.lo,p.one);
        output[i]=Ds(pair.x,pair.y);
    }
}
