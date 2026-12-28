// Two ordered dispatches per time step. Corrector writes the old solution
// in place because all spatial differences there read the predictor only.
struct Params {
    shape: vec3<u32>,
    periodic: u32,
    hi: vec4<f32>,
    lo: vec4<f32>,
    one: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> field: array<Ds>;
@group(0) @binding(2) var<storage, read_write> output: array<Ds>;

fn euler(i:u32) -> Ds {
    let center=field[i];
    var change=Ds(p.hi.w,p.lo.w);
    var stride=1u;
    for (var axis=0u;axis<3u;axis++){
        let n=p.shape[axis];
        if n>1u {
            let j=(i/stride)%n;
            var l=i;
            var r=i;
            if j>0u {l-=stride;} else if p.periodic!=0u {l+=(n-1u)*stride;}
            if j+1u<n {r+=stride;} else if p.periodic!=0u {r-=(n-1u)*stride;}
            let jump=ds_add(ds_sub(field[l],center,p.one),ds_sub(field[r],center,p.one),p.one);
            change=ds_add(change,ds_mul(jump,Ds(p.hi[axis],p.lo[axis])),p.one);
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
