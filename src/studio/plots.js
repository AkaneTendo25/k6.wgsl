// @ts-check
export function idle(canvas) {
  const {width:w,height:h}=canvas, ctx=canvas.getContext('2d');
  ctx.clearRect(0,0,w,h);
  // Subtle film-gate calibration crosshair and aspect guide on matte obsidian.
  ctx.strokeStyle='#24201a';
  ctx.lineWidth=1;
  ctx.strokeRect(24.5,24.5,w-49,h-49);
  ctx.beginPath();
  ctx.moveTo(w/2-18,h/2+.5); ctx.lineTo(w/2+18,h/2+.5);
  ctx.moveTo(w/2+.5,h/2-18); ctx.lineTo(w/2+.5,h/2+18);
  ctx.stroke();
  ctx.strokeStyle='#3a3126';
  const b=18;
  for (const [x,y,dx,dy] of [[24,24,1,1],[w-24,24,-1,1],[24,h-24,1,-1],[w-24,h-24,-1,-1]]) {
    ctx.beginPath();
    ctx.moveTo(x+dx*b,y); ctx.lineTo(x,y); ctx.lineTo(x,y+dy*b);
    ctx.stroke();
  }
}

export function wave(canvas,data) {
  const {width:w,height:h}=canvas, ctx=canvas.getContext('2d');
  ctx.clearRect(0,0,w,h);
  ctx.fillStyle='#24201a';
  ctx.fillRect(0,Math.floor(h/2),w,1);
  if (!data?.length) return;
  ctx.fillStyle='#e58a3c';
  let peak=1e-10;
  for (const x of data) peak=Math.max(peak,Math.abs(x));
  for (let x=0;x<w;x+=3) {
    let a=0;
    const lo=Math.floor(x*data.length/w), hi=Math.max(lo+1,Math.floor((x+3)*data.length/w));
    for (let i=lo;i<hi&&i<data.length;i++) a=Math.max(a,Math.abs(data[i]));
    const amp=Math.max(1,Math.round(a*(h*0.44)/peak));
    ctx.fillRect(x,Math.floor(h/2-amp),2,amp*2);
  }
}

export function plot(canvas,losses,steps) {
  const ctx=canvas.getContext('2d'), max=Math.max(...losses,0.001)*1.08;
  ctx.clearRect(0,0,840,400);
  ctx.font='15px ui-monospace, Consolas, monospace';
  ctx.fillStyle='#8f8578';
  ctx.strokeStyle='#24201a';
  ctx.lineWidth=1;
  for (let i=0;i<=4;i++) {
    const y=28.5+i*80;
    ctx.fillText((max*(4-i)/4).toFixed(3),10,y+5);
    ctx.beginPath(); ctx.moveTo(76,y); ctx.lineTo(818,y); ctx.stroke();
  }
  ctx.fillText('1',76,382);
  ctx.fillText('STEP',418,382);
  ctx.fillText(String(steps),782,382);
  if (!losses.length) return;
  ctx.strokeStyle=ctx.fillStyle='#e58a3c';
  ctx.lineWidth=2.5;
  ctx.beginPath();
  losses.forEach((y,i)=>{
    const x=76+i*740/Math.max(1,steps-1), top=348-320*y/max;
    if (i===0) ctx.moveTo(x,top); else ctx.lineTo(x,top);
  });
  ctx.stroke();
  losses.forEach((y,i)=>{
    const x=76+i*740/Math.max(1,steps-1), top=348-320*y/max;
    ctx.fillRect(x-2.5,top-2.5,5,5);
  });
}
