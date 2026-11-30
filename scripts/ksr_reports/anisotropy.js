/* Pure calculation engine. Float64 inputs, native coordinates, no fits. */
const AnisotropyEngine = (() => {
  const mod = (x, n) => ((x % n) + n) % n;
  const finite = Number.isFinite;
  function selectors(chi, center, halfwidth, pols) {
    if (!finite(center) || !finite(halfwidth) || halfwidth <= 0 || halfwidth > 45)
      throw Error('χ halfwidth must be greater than 0 and at most 45°');
    center = mod(center, 360);
    const selected = chi.map(x => {const d=mod(x-center+180,360)-180; return d>=-halfwidth && d<halfwidth;});
    const companion = chi.map(x => {const d=mod(x-center-90+180,360)-180; return d>=-halfwidth && d<halfwidth;});
    if (!selected.some(Boolean) || !companion.some(Boolean)) throw Error('No native χ bins in this wedge or its companion');
    const distances=pols.map(pol=>Math.abs(mod(center-pol+90,180)-90));
    if (Math.abs(distances[0]-distances[1])<=1e-8+1e-5*Math.abs(distances[1]))
      throw Error('This χ center is equally aligned with both polarizations');
    return {selected, companion, parallel:distances[0]<distances[1]?0:1};
  }
  function calculate(source, raw, energyIndex, center, halfwidth) {
    const {chi,q,normalization,caps,polarizations,energies}=source;
    const nc=chi.length,nq=q.length,ne=energies.length;
    if(raw.length!==2*ne*nc*nq)throw Error('Embedded clean array size does not match its coordinates');
    const sel=selectors(chi,center,halfwidth,polarizations), para=sel.parallel, perp=1-para;
    const rawAt=(p,c,j)=>raw[((p*ne+energyIndex)*nc+c)*nq+j];
    const pointwise=new Float64Array(nq).fill(NaN), delongchamp=new Float64Array(nq).fill(NaN), classic=new Float64Array(nq).fill(NaN);
    const support={pointwise:new Uint8Array(nc*nq),classic:new Uint8Array(nc*nq),delongchamp:new Uint8Array(nc*nq),companion:new Uint8Array(nc*nq)};
    for(let j=0;j<nq;j++) {
      if(q[j]>caps[energyIndex])continue;
      const rings=[0,0];
      for(let p=0;p<2;p++) {let sum=0,n=0;for(const c of normalization){const x=rawAt(p,c,j);if(finite(x)){sum+=x;n++;}}rings[p]=n?sum/n:NaN;}
      let sumA=0,nA=0,sumP=0,sumS=0,nNorm=0,primaryP=0,primaryS=0,nPrimary=0,compP=0,compS=0,nComp=0;
      for(let c=0;c<nc;c++) {
        const rp=rawAt(para,c,j),rs=rawAt(perp,c,j),rawOK=finite(rp)&&finite(rs);
        if(sel.selected[c]) {
          if(rawOK){primaryP+=rp;primaryS+=rs;nPrimary++;}
          const p=finite(rings[para])&&rings[para]!==0?rp/rings[para]:NaN;
          const s=finite(rings[perp])&&rings[perp]!==0?rs/rings[perp]:NaN;
          if(finite(p)&&finite(s)) {
            sumP+=p;sumS+=s;nNorm++;support.classic[c*nq+j]=1;
            const den=p+s,a=(p-s)/den;
            if(finite(den)&&den!==0&&finite(a)){sumA+=a;nA++;support.pointwise[c*nq+j]=1;}
          }
        }
        if(sel.companion[c]&&rawOK){compP+=rp;compS+=rs;nComp++;}
      }
      if(nA)pointwise[j]=sumA/nA;
      if(nNorm) {const p=sumP/nNorm,s=sumS/nNorm,d=p+s,a=(p-s)/d;if(finite(d)&&d!==0&&finite(a))classic[j]=a;}
      if(nPrimary&&nComp) {
        const a=primaryP/nPrimary,b=primaryS/nPrimary,c=compP/nComp,d=compS/nComp;
        if([a,b,c,d].every(x=>finite(x)&&x>0)) {
          const value=Math.tanh(.25*(Math.log(a)+Math.log(d)-Math.log(b)-Math.log(c)));
          if(finite(value))delongchamp[j]=value;
          for(let k=0;k<nc;k++)if(finite(rawAt(para,k,j))&&finite(rawAt(perp,k,j))){if(sel.selected[k])support.delongchamp[k*nq+j]=1;if(sel.companion[k])support.companion[k*nq+j]=1;}
        }
      }
    }
    return {pointwise,delongchamp,classic,support,selectors:sel};
  }
  function washingGroups(samples,tolerance=.05) {
    const sorted=[...samples].sort((a,b)=>(b.mw??-Infinity)-(a.mw??-Infinity)||a.id.localeCompare(b.id));
    const groups=[];
    for(const sample of sorted){let group=groups[groups.length-1];if(!group||!finite(sample.mw)||!finite(group.mw)||Math.abs(group.mw-sample.mw)>tolerance*Math.max(group.mw,sample.mw)){group={mw:sample.mw,samples:[]};groups.push(group);}group.samples.push(sample);}
    for(const group of groups)group.samples.sort((a,b)=>((a.wash==='washed')?1:0)-((b.wash==='washed')?1:0)||a.id.localeCompare(b.id));
    return groups;
  }
  function mwColors(samples) {
    const known=samples.map(s=>s.mw).filter(x=>finite(x)&&x>0);
    const colors=new Map(),anchors=[[121,91,179],[75,149,216],[41,195,192],[143,211,113],[251,230,123]];
    const low=Math.log10(Math.min(...known)),high=Math.log10(Math.max(...known));
    for(const sample of samples) {
      if(!finite(sample.mw)||sample.mw<=0){colors.set(sample.id,'#bac6d4');continue;}
      const t=high===low?.5:(Math.log10(sample.mw)-low)/(high-low),position=t*(anchors.length-1);
      const i=Math.min(anchors.length-2,Math.floor(position)),fraction=position-i;
      const rgb=anchors[i].map((x,j)=>Math.round(x+(anchors[i+1][j]-x)*fraction));
      colors.set(sample.id,'rgb('+rgb.join(',')+')');
    }
    return colors;
  }
  function fringeHeight(q,values,lower,upper,qCap=Infinity) {
    if(!finite(lower)||!finite(upper)||lower<0||lower>=upper)throw Error('Enter a nonnegative fringe q min smaller than q max');
    if(q.length!==values.length)throw Error('Fringe q/value lengths differ');
    const nodes=q.map((x,i)=>({q:x,a:values[i],i})).filter(x=>x.q>=lower&&x.q<=upper).sort((a,b)=>a.q-b.q);
    if(!q.length||lower<Math.min(...q)||upper>Math.max(...q)||upper>qCap)return {status:'incomplete',reason:'Window extends beyond the saved grid or usable q cap'};
    if(nodes.length<3)return {status:'incomplete',reason:'Fewer than three native q bins in this window'};
    if(nodes.some(x=>!finite(x.a)))return {status:'incomplete',reason:'Missing/invalid anisotropy bins in this window'};
    let maximum=nodes[0],minimum=nodes[0];
    for(const node of nodes){if(node.a>maximum.a)maximum=node;if(node.a<minimum.a)minimum=node;}
    if(maximum.a===minimum.a)return {status:'incomplete',reason:'No resolved peak-to-trough variation'};
    if([maximum,minimum].some(x=>x===nodes[0]||x===nodes[nodes.length-1]))return {status:'incomplete',reason:'Peak or trough is at a window edge; expand or reposition the window'};
    return {status:'measured',height:maximum.a-minimum.a,maximum,minimum,n:nodes.length};
  }
  function fringeMeasurement(q,values,lower,upper,qCap=Infinity,mode='height',referenceLower=null,referenceUpper=null) {
    if(mode==='height') {
      const result=fringeHeight(q,values,lower,upper,qCap);
      return result.status==='measured'?{...result,value:result.height}:result;
    }
    if(!['max_reference','min_reference'].includes(mode))throw Error('Unknown fringe measure');
    function windowStats(lo,hi,name,minBins) {
      if(!finite(lo)||!finite(hi)||lo<0||lo>=hi)throw Error('Enter a nonnegative '+name+' q min smaller than q max');
      if(q.length!==values.length)throw Error('q/value lengths differ');
      if(!q.length||lo<Math.min(...q)||hi>Math.max(...q)||hi>qCap)return {reason:name+' window extends beyond the saved grid or usable q cap'};
      const nodes=q.map((x,i)=>({q:x,a:values[i],i})).filter(x=>x.q>=lo&&x.q<=hi).sort((a,b)=>a.q-b.q);
      if(nodes.length<minBins)return {reason:'Too few native q bins in the '+name+' window'};
      if(nodes.some(x=>!finite(x.a)))return {reason:'Missing/invalid anisotropy in the '+name+' window'};
      return {nodes};
    }
    const fringe=windowStats(lower,upper,'fringe',3);
    if(fringe.reason)return {status:'incomplete',reason:fringe.reason};
    let maximum=fringe.nodes[0],minimum=fringe.nodes[0];
    for(const node of fringe.nodes){if(node.a>maximum.a)maximum=node;if(node.a<minimum.a)minimum=node;}
    const chosen=mode==='max_reference'?maximum:minimum;
    if(maximum.a===minimum.a||chosen===fringe.nodes[0]||chosen===fringe.nodes[fringe.nodes.length-1])return {status:'incomplete',reason:'Chosen fringe extremum is unresolved or at a window edge'};
    const reference=windowStats(referenceLower,referenceUpper,'reference',1);
    if(reference.reason)return {status:'incomplete',reason:reference.reason};
    const mean=reference.nodes.reduce((sum,node)=>sum+node.a,0)/reference.nodes.length,value=chosen.a-mean;
    if(!finite(value))return {status:'incomplete',reason:'Nonfinite extremum-minus-reference difference'};
    return {status:'measured',value,maximum,minimum,n:fringe.nodes.length,reference:{mean,n:reference.nodes.length,lower:referenceLower,upper:referenceUpper}};
  }
  function boundaryPixels(mask,width,height) {
    if(mask.length!==width*height)throw Error('Outline mask dimensions differ');
    const boundary=new Uint8Array(mask.length);
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){const i=y*width+x;if(mask[i]&&(x===0||y===0||x===width-1||y===height-1||!mask[i-1]||!mask[i+1]||!mask[i-width]||!mask[i+width]))boundary[i]=1;}
    return boundary;
  }
  return {calculate,selectors,washingGroups,mwColors,fringeHeight,fringeMeasurement,boundaryPixels};
})();
