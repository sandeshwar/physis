// Read neighbours only from the current plane. Reuse the previous plane for
// the result because its old values are needed only by the owning invocation.
struct Settings {
    shape: vec3<u32>,
    count: u32,
    ratio_hi: f32,
    ratio_lo: f32,
    one: f32,
    rigid: u32,
}
@group(0) @binding(0) var<uniform> p: Settings;
@group(0) @binding(1) var<storage,read> field: array<Ds>;
@group(0) @binding(2) var<storage,read_write> previous: array<Ds>;
@group(0) @binding(3) var<storage,read> fluid: array<u32>;

fn delta(j:u32, inside:bool, center:Ds)->Ds {
    if inside && fluid[j]!=0u { return ds_sub(field[j],center,p.one); }
    if p.rigid==1u { return ds_from_f32(0.0); }
    return ds_neg(center);
}

@compute @workgroup_size(128)
fn advance(@builtin(global_invocation_id) id:vec3<u32>) {
    let i=id.x;
    if i>=p.count || fluid[i]==0u {return;}
    let u=field[i];
    var lap=ds_from_f32(0.0);
    var stride=1u;
    for(var a=0u;a<3u;a++){
        let n=p.shape[a];
        if n>1u {
            let j=(i/stride)%n;
            let d=ds_add(delta(i-stride,j>0u,u),delta(i+stride,j+1u<n,u),p.one);
            lap=ds_add(lap,d,p.one);
            stride*=n;
        }
    }
    let increment=ds_add(ds_sub(u,previous[i],p.one),ds_mul(lap,Ds(p.ratio_hi,p.ratio_lo)),p.one);
    previous[i]=ds_add(u,increment,p.one);
}
