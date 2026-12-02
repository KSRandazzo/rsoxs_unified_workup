// Test the actual report's array decoder and Canvas drawing functions without
// network dependencies. DOM layout still needs a visual browser smoke test.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const html=fs.readFileSync(process.argv[2],'utf8');
const source=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].at(-1)[1];
new vm.Script(source); // Compile the entire UI, including the lazy gallery.
class Context{
 constructor(){this.rectangles=[];this.transforms=[];this.images=[];}
 fillRect(...bounds){this.rectangles.push({bounds,color:this.fillStyle});}
 putImageData(image){this.pixels=image;}
 drawImage(canvas,...bounds){this.images.push({pixels:canvas.context.pixels,bounds});}
 translate(x,y){this.transforms.push(['translate',x,y]);}
 scale(x,y){this.transforms.push(['scale',x,y]);}
}
class Canvas{constructor(){this.context=new Context();}getContext(){return this.context;}}
const sandbox={document:{getElementById:()=>({textContent:JSON.stringify({arrays:input.arrays})}),createElement:()=>new Canvas()},
 window:{devicePixelRatio:1},console,Blob,Response,DecompressionStream,atob,Uint8Array,Uint8ClampedArray,
 Uint16Array,Uint32Array,Int8Array,Int16Array,Int32Array,BigUint64Array,BigInt64Array,Float32Array,Float64Array,
 ImageData:class{constructor(data,width,height){Object.assign(this,{data,width,height});}},
 Float16Array:globalThis.Float16Array};
vm.createContext(sandbox);vm.runInContext(source.split('let generation=')[0],sandbox);
// Regression: widen only the incident-flux figure to include its actual title.
// Figure-level text is measured; out-of-bounds data paths are deliberately ignored.
function titleFixture(bounds){
 const text={localName:'g',id:'f1_0_text_23',getBBox:()=>bounds};
 const data={localName:'g',id:'f1_0_axes_1',getBBox:()=>{throw Error('Must not measure axes/data');}};
 const rectangle={attributes:{d:'M 0 360 L 504 360 L 504 0 L 0 0 z'},
  setAttribute(name,value){this.attributes[name]=value;}};
 const background={localName:'g',id:'f1_0_patch_1',querySelector:()=>rectangle};
 const root={localName:'g',id:'f1_0_figure_1',children:[background,text,data]};
 return {children:[root],rectangle,viewBox:{baseVal:{x:0,y:0,width:504,height:360}},attributes:{},
  setAttribute(name,value){this.attributes[name]=value;}};
}
const flux={name:'incident-flux-monitor-review'};
const clipped=titleFixture({x:-30,width:564});
assert.deepEqual(Array.from(sandbox.fitFluxTitle(clipped,flux)),[-36,0,576,360]);
assert.equal(clipped.attributes.viewBox,'-36 0 576 360');
assert.equal(clipped.rectangle.attributes.d,'M -36 360 L 540 360 L 540 0 L -36 0 z');
const unchanged=titleFixture({x:100,width:304});
assert.equal(sandbox.fitFluxTitle(unchanged,flux),null);
assert.deepEqual(unchanged.attributes,{});
assert.equal(unchanged.rectangle.attributes.d,'M 0 360 L 504 360 L 504 0 L 0 0 z');
const other=titleFixture({x:-30,width:564});
assert.equal(sandbox.fitFluxTitle(other,{name:'anisotropy-review'}),null);
assert.deepEqual(other.attributes,{});
assert.equal(other.rectangle.attributes.d,'M 0 360 L 504 360 L 504 0 L 0 0 z');
const invalid=titleFixture({x:NaN,width:10});
assert.equal(sandbox.fitFluxTitle(invalid,flux),null);
assert.equal(sandbox.fitFluxTitle({children:[]},flux),null);
assert.ok(source.includes('if(expanded)drawing.style.aspectRatio=expanded[2]'));
(async()=>{
 for(const layer of input.figure.layers){
  const canvas=new Canvas();await sandbox.drawLayer(canvas,layer,input.figure);
  assert.ok(canvas.width>0&&canvas.height>0);
  if(layer.kind==='mesh'){
   assert.equal(canvas.context.rectangles.length,layer.shape[0]*layer.shape[1]);
   assert.ok(canvas.context.rectangles.every(x=>x.bounds.every(Number.isInteger)));
   assert.ok(canvas.context.rectangles.some(x=>x.color==='rgba(0,0,0,0)'));
  }else if(layer.kind==='image'){
   assert.equal(canvas.context.images.length,1);assert.ok(canvas.context.images[0].pixels.data.length>0);
   assert.equal(canvas.context.transforms.some(x=>x[0]==='scale'&&x[2]===-1),layer.flip_y);
  }
 }
 const floats=(await sandbox.unpack(input.float_key)).values;
 assert.equal(floats[0],.1);assert.ok(Number.isNaN(floats[1]));assert.ok(Object.is(floats[2],-0));
 const integers=(await sandbox.unpack(input.int_key)).values;assert.equal(integers[0],2n**60n);
 console.log('Offline decoder and numerical image/mesh Canvas recipes passed; full JavaScript parses.');
})().catch(error=>{console.error(error);process.exit(1);});
