enable subgroups;

struct Params {
  start:u32, heads:u32, kvHeads:u32, nq:u32, nk:u32, width4:u32,
  frame:u32, pairMask:u32, queryMask:u32, keyMask:u32, column:u32
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> q:array<vec4f>;
@group(0) @binding(2) var<storage,read> k:array<vec4f>;
@group(0) @binding(3) var<storage,read> v:array<vec4f>;
@group(0) @binding(4) var<storage,read> mask:array<u32>;
@group(0) @binding(5) var<storage,read_write> y:array<vec4f>;
@group(0) @binding(6) var<storage,read_write> stats:array<vec2f>;

// Two queries per lane group. Keep eight vec4s per lane for either
// head width. Halve the panels on devices limited to 16 KiB.
override WIDTH:u32;
const PART=8u;
override PANEL:u32=512;
override MASKED:u32; // 0 dense, 1 key padding, 2 general, 3 dense tail
const BQ=64u;
var<workgroup> keys:array<vec4f,PANEL>;
var<workgroup> vals:array<vec4f,PANEL>;
var<workgroup> nextRow:atomic<u32>;

fn valid(batch:u32,i:u32,j:u32)->bool{
  if(i>=p.nq || j>=p.nk){return false;}
  if(p.frame!=0 && j/p.frame>i/p.frame){return false;}
  if(p.queryMask!=0 && mask[p.queryMask+batch*p.nq+i]==0){return false;}
  if(p.keyMask!=0 && mask[p.keyMask+batch*p.nk+j]==0){return false;}
  return p.pairMask==0 || mask[p.pairMask+(batch*p.nq+i)*p.nk+j]!=0;
}

// Two or four adjacent lanes share two queries and reuse each K/V vector.
// Reserve rows once since subgroup order can differ from local indices.
@compute @workgroup_size(BQ*WIDTH/(2*PART))
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) id:u32,
        @builtin(subgroup_invocation_id) sid:u32,@builtin(subgroup_size) size:u32){
  let lanes=WIDTH/PART;
  let bk=PANEL/WIDTH;
  var first=0u;
  if(sid==0){first=atomicAdd(&nextRow,size/lanes);}
  let tile=p.start+g.x;
  let stride=(p.nq+BQ-1)/BQ;
  let bh=tile/stride;
  let i=tile%stride*BQ+subgroupBroadcastFirst(first)+sid/lanes;
  let row=bh*p.nq+i;
  let lane=sid%lanes;
  let base=bh/(p.heads/p.kvHeads)*p.nk;
  let batch=bh/p.heads;
  let scale=inverseSqrt(f32(4*WIDTH))*1.4426950408889634; // log2(e)
  var query:array<vec4f,2*PART>;
  var acc:array<vec4f,2*PART>;
  for(var r=0u;r<PART;r++){
    query[r+PART]=q[(bh*p.nq+min(i+BQ/2,p.nq-1))*WIDTH+lane+r*lanes];
    query[r]=q[(bh*p.nq+min(i,p.nq-1))*WIDTH+lane+r*lanes];
  }
  var high=vec2f(-3.402823e38);
  var denom=vec2f(0);
  // All queries of this workgroup mask future frames. The bound is
  // workgroup-uniform, including for the final partial query tile.
  var end=p.nk;
  if(MASKED==2 && p.frame!=0){
    let last=min(p.nq,(tile%stride+1)*BQ)-1;
    end=min(end,(last/p.frame+1)*p.frame);
  }
  for(var t=0u;t<end;t+=bk){
    for(var r=id;r<PANEL;r+=BQ*WIDTH/(2*PART)){
      let index=(base+min(t+r/WIDTH,p.nk-1))*WIDTH+r%WIDTH;
      keys[r]=k[index];vals[r]=v[index];
    }
    workgroupBarrier();
    // Normalize in 16-key slices to bound live scores and handle short final tiles.
    for(var off=0u;off<bk && t+off<p.nk;off+=16){
      var prob:array<vec2f,16>;
      let old=high;
      for(var j=0u;j<min(16u,bk);j++){
        var s=vec4f(0);var b=vec4f(0);
        for(var r=0u;r<PART;r++){
          let a=keys[(off+j)*WIDTH+lane+r*lanes];
          s=fma(query[r],a,s);
          b=fma(query[r+PART],a,b);
        }
        var score=vec2f(dot(s,vec4f(1)),dot(b,vec4f(1)));
        if(lanes==4){score+=subgroupShuffleXor(score,2);}
        score+=subgroupShuffleXor(score,1);
        score*=scale;
        if(MASKED==1){
          score=select(vec2f(-3.402823e38),score,t+off+j<p.nk && mask[p.keyMask+batch*p.nk+t+off+j]!=0);
        }else if(MASKED==2){
          let ok=vec2<bool>(valid(batch,i,t+off+j),valid(batch,i+BQ/2,t+off+j));
          score=select(vec2f(-3.402823e38),score,ok);
        }else if(MASKED==3 && t+off+j>=p.nk){
          score=vec2f(-3.402823e38);
        }
        high=max(high,score);
        prob[j]=score;
      }
      let factor=exp2(old-high);
      denom*=factor;
      for(var r=0u;r<PART;r++){acc[r]*=factor.x;acc[r+PART]*=factor.y;}
      for(var j=0u;j<min(16u,bk);j++){
        var w=exp2(prob[j]-high);
        if(MASKED!=0){w=select(w,vec2f(0),prob[j]==vec2f(-3.402823e38));}
        denom+=w;
        for(var r=0u;r<PART;r++){
          let a=vals[(off+j)*WIDTH+lane+r*lanes];
          acc[r]=fma(vec4f(w.x),a,acc[r]);
          acc[r+PART]=fma(vec4f(w.y),a,acc[r+PART]);
        }
      }
    }
    workgroupBarrier();
  }
  for(var h=0u;h<2;h++){
    if(i+h*(BQ/2)>=p.nq){break;}
    let dst=row+h*(BQ/2);
    let inv=1/max(denom[h],1.0);
    for(var r=0u;r<PART;r++){y[dst*WIDTH+lane+r*lanes]=acc[r+h*PART]*inv;}
    if(lane==0){
      // Backward consumes the natural-log normalizer.
      let lse=high[h]*0.6931471805599453+log(max(denom[h],1.0));
      stats[dst]=vec2f(select(0.0,lse,denom[h]>0),0);
    }
  }
}
