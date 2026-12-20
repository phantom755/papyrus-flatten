// Run with Node.js against a fully populated local review page. No external packages.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const page = fs.readFileSync(process.argv[2],"utf8");
const code = page.split("<script>")[1].split("</script>")[0];
class Element {
    constructor(value) {
        this.style={setProperty:(k,v)=>this.style[k]=v};
        this.children=[];
        this.dataset={value};
    }
    append(...items){this.children.push(...items)}
    querySelectorAll(s){assert.equal(s,"button");return this.children}
    setAttribute(k,v){this[k]=v}
    addEventListener(k,v){this[k]=v}
    replaceChildren(){this.children=[]}
    getBoundingClientRect(){return {top:0,left:0,width:500,height:500}}
}
const ids=Array.from(page.matchAll(/\bid=["'](\w+)["']/g),m=>m[1]);
const dom=Object.fromEntries(ids.map(id=>[id,new Element()]));
dom.modes.append(...["fibers","raw","xy"].map(v=>new Element(v)));
dom.zooms.append(...["1","2","4"].map(v=>new Element(v)));
const document={getElementById:k=>dom[k], createElement:()=>new Element()};
const context={document, Image:Element,assert,dom};
vm.runInNewContext(code,context);
assert.equal(dom.tabs.children.length,4);
let frames=0;
for(const tab of dom.tabs.children){
    tab.onclick();
    assert.ok(dom.meta.textContent.includes(tab.textContent));
    for(const m of dom.modes.children){
        m.onclick();
        assert.equal(dom.cases.children.length,4);
        for(const item of dom.cases.children){
            const panel=item.children[1], image=panel.children[0];
            assert.ok(image.src.startsWith("data:image/png;base64,iVBOR"));
            const pos={clientX:225,clientY:100,pointerType:"mouse"};
            dom.zooms.children[1].onclick();
            panel.pointermove(pos);
            assert.equal(dom.cases.style["--origin"],"45% 20%");
            panel.click(pos);
            assert.equal(dom.cases.style["--zoom"],4);
            frames++;
        }
        if(m.dataset.value !== "xy") {
            dom.screen.onclick();
            const panel=dom.cases.children[3];
            assert.equal(panel.children[0].children[0].textContent,"CT screen");
            assert.ok(panel.children[1].children[0].src.startsWith("data:image/png;base64,iVBOR"));
            dom.screen.onclick();
            frames++;
        }
        assert.ok(!dom.report.textContent.includes("NaN"));
        assert.ok(!dom.screenReport.textContent.includes("NaN"));
    }
}
console.log("Checked",frames,"image panels across four scans using a simulated DOM.");
