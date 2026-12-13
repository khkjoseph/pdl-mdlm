const el = id => document.getElementById(id)
let causal=false, shown=false, step=1
const buttons=[...el('steps').children]
function draw(){
  el('bi').setAttribute('aria-pressed',!causal)
  el('ar').setAttribute('aria-pressed',causal)
  buttons.forEach((b,i)=>b.setAttribute('aria-pressed',step===i))
  el('reveal').textContent=shown?'Mask again':'Reveal “river”'
  let paths='', boxes=''
  const words=['The','[MASK]','crossed','the',shown?'river':'[MASK]']
  words.forEach((word,i)=>{
    const x=60+120*i, allowed=!causal||i===4
    for(let r=0;r<=step;r++){
      const y=26+r*90
      const active=shown && (i===4 || (r>0 && allowed))
      if(r) paths+='<path d="M'+x+' '+(y-68)+'v46" stroke="'+(active?'#148476':'#c4d2d0')+'" stroke-width="3"/>'
      if(r===1 && allowed && i!==4)
        paths+='<path d="M540 48 Q540 68 '+x+' 94" fill="none" stroke="#df7537" stroke-width="3" '+(shown?'':'stroke-dasharray="6 5"')+'/>'
      const fill=i===4?'#ffcf9f':active?'#a5e6d8':'#edf1f3'
      boxes+='<g transform="translate('+x+' '+y+')"><rect x="-56" y="-22" width="112" height="44" rx="9" fill="'+fill+'"/><text y="7" fill="#143742">'+word+'</text></g>'
    }
  })
  el('diagram').setAttribute('viewBox','0 0 600 '+(52+step*90))
  el('diagram').innerHTML=paths+boxes
  el('caption').textContent=!shown?'Both gaps are masked. Reveal the last word to follow its possible influence.':
    !step?'Only the last input changed. The first mask still has its original embedding.':
    causal?'The first gap cannot read “river”. The causal rule blocks information from its right.':
    step===1?'The first mask can now read “river”. Green means a change is possible, even where the text stays the same.':
    'Each position processes its own numbers. The first mask can carry the river clue into the next block.'
}
el('bi').onclick=()=>{causal=false; draw()}
el('ar').onclick=()=>{causal=true; draw()}
el('reveal').onclick=()=>{shown=!shown; draw()}
buttons.forEach((b,i)=>b.onclick=()=>{step=i; draw()})
draw()

const fmt=n=>n.toPrecision(3)
let focusCell
function render(view,peak){
  const stage=el('stage').selectedIndex, tokens=Object.entries(view.tokens)

  el('max').textContent=fmt(peak)+' L2'
  el('context').textContent='Position '+view.source+' · [MASK] → '+view.tokens[view.source].label+
    '   /   Top guess changed at '+view.changes+' of '+view.count+' remaining masks.'+
    (view.shared?' Shared targets: '+view.sharedChanges+' of '+view.shared+' changed · mean KL '+fmt(view.sharedKL)+' nats.':'')
  const table=document.createElement('table')
  const header=table.insertRow()
  for(const s of ['Token ↓',...Array.from({length:12},(_,i)=>i+1)]){
    header.appendChild(document.createElement('th')).textContent=s
  }
  let selected, firstMask, match
  for(const [k,t] of tokens){
    const row=table.insertRow(), title=row.appendChild(document.createElement('th'))
    title.textContent=k+' '+t.label
    title.style.color=t.group==='source'?'#b34912':t.group==='masked'?'#14619f':'#314649'
    for(let i=0;i<12;i++){
      const btn=row.insertCell().appendChild(document.createElement('button'))
      const value=t.values[3*i+stage], f=Math.sqrt(value/(peak||1))
      btn.style.background='rgb('+[239-233*f,247-149*f,245-157*f].join(',')+')'
      btn.title=title.textContent+' · block '+(i+1)+' · L2 '+fmt(value)
      btn.setAttribute('aria-label',btn.title)
      btn.onclick=()=>{
        if(selected) selected.style.outline=''
        focusCell=[k,i]
        selected=btn
        btn.style.outline='3px solid #e5803e'
        const [a,b,c]=t.values.slice(3*i,3*i+3).map(fmt)
        el('reading').textContent=title.textContent+' · Block '+(i+1)+' · L2 at input '+a+' → attention '+b+' → MLP '+c+
          (t.patches?' | Top guess '+JSON.stringify(t.before)+' → '+JSON.stringify(t.after)+' · KL '+fmt(t.kl)+' nats':'')
        el('patch').textContent=t.patches?'Mask '+k+' · Fresh guess '+JSON.stringify(t.after)+' | Replace the source after block '+
          t.patches.map(p=>(p.layer+1)+' → '+JSON.stringify(p.word)+' (KL '+fmt(p.kl)+' nats)').join(' · '):
          'Choose a blue [MASK] row to inspect the effect of replacing the orange source.'
      }
      if(!firstMask && t.patches) firstMask=btn
      if(focusCell && focusCell[0]===k && focusCell[1]===i) match=btn
    }
  }
  el('matrix').replaceChildren(table)
  const active=match||firstMask
  active.click()
  el('matrix').scrollLeft=Math.max(0,active.getBoundingClientRect().right-el('matrix').getBoundingClientRect().right+6)
}
fetch('data/forward_information_flow.json').then(async response=>{
  if(response.status===404) return
  if(!response.ok) throw Error()
  const data=await response.json()
  const sample=el('sample')
  const length=el('length'), lengths=data.lengths||[null]
  const count=data.examples.length/lengths.length
  for(let i=0;i<count;i++) sample.add(new Option('Passage '+(i+1)))
  lengths.forEach(n=>length.add(new Option(n+' tokens')))
  length.hidden=!data.lengths
  function refresh(){
    const series=data.examples.filter((_,i)=>i%count===sample.selectedIndex)
    const peak=Math.max(...series.flatMap(v=>Object.values(v.tokens).flatMap(t=>t.values)))
    render(series[length.selectedIndex],peak)
  }
  sample.onchange=()=>{focusCell=null;refresh()}
  length.onchange=el('stage').onchange=refresh
  refresh()
  el('status').textContent='RECORDED MDLM · OPENWEBTEXT · FIXED σ '+fmt(data.sigma)
  el('empty').hidden=true
  el('live').hidden=false
}).catch(()=>el('status').textContent='TRACE UNAVAILABLE · SERVE THE SITE OVER HTTP')

