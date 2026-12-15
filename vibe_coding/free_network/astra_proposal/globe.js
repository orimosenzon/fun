// Orthographic projection and the same coastline data used by the main project.
const coast = earth.feature(land, land.objects.land)
const grid = earth.geoGraticule10()
const center = [-12, 21]
const mapPin = (xy, ids, small) => {
  const [x,y] = xy.map(v=>v/4)
  const count = ids.length
  const title = count>1 ? count+' חברים באזור' : people[ids[0]].name+' · '+people[ids[0]].city
  return `<button class="map-pin ${count>1?'cluster':''}" data-act="place" data-key="${ids.join(',')}" aria-label="${title}" title="${title}" style="left:${x}%;top:${y}%">
    ${avatar(ids[0],small?31:42)}${count>1?`<b>+${count-1}</b>`:''}</button>`
}
function globeView(small=false) {
  return `<div class="sky ${small?'mini':''}">
    <i class="cloud c1"></i><i class="cloud c2"></i><i class="cloud c3"></i>
    <div class="planet" role="group" aria-label="גלובוס החברים, אפשר לגרור לסיבוב" tabindex="0">
      <canvas width="800" height="800"></canvas><div class="pins"></div>
    </div>
  </div>`
}
function drawGlobe(node) {
  const canvas = node.querySelector('canvas')
  const ctx = canvas.getContext('2d')
  ctx.scale(2,2)
  const small = node.parentElement.classList.contains('mini')
  const projection = earth.geoOrthographic().precision(.45).scale(198).translate([200,200])
  const path = earth.geoPath(projection,ctx)
  const position = [...center]
  function render() {
    projection.rotate([-position[0],-position[1]])
    ctx.clearRect(0,0,400,400)
    ctx.beginPath()
    path(coast)
    ctx.fillStyle = '#9cc88c'
    ctx.fill()
    ctx.strokeStyle = '#80b07a'
    ctx.lineWidth = .9
    ctx.stroke()
    ctx.beginPath()
    path(grid)
    ctx.strokeStyle='rgba(255,255,255,.36)'
    ctx.lineWidth = small ? 1 : .7
    ctx.stroke()
    const pins = []
    for (const [longlat,ids] of places) {
      if (earth.geoDistance(longlat,position) > 1.53) continue
      const point = projection(longlat)
      const nearby = pins.find(([p])=>Math.hypot(p[0]-point[0],p[1]-point[1]) < (small?72:49))
      if (nearby) nearby[1].push(...ids)
      else pins.push([point,[...ids]])
    }
    node.querySelector('.pins').innerHTML = pins.map(p=>mapPin(...p,small)).join('')
  }
  let origin
  node.addEventListener('pointerdown', e=>{
    if(e.target.closest('button')) return
    origin = [e.clientX,e.clientY,...position]
    node.setPointerCapture(e.pointerId)
  })
  node.addEventListener('pointermove',e=>{
    if (!origin) return
    const ratio=120/node.offsetWidth
    position[0]=origin[2]-(e.clientX-origin[0])*ratio
    position[1]=Math.max(-75,Math.min(75,origin[3]+(e.clientY-origin[1])*ratio))
    render()
  })
  node.addEventListener('lostpointercapture',()=>origin=null)
  node.addEventListener('keydown',e=>{
    if(!e.key.startsWith('Arrow'))return
    e.preventDefault()
    if(e.key==='ArrowRight') position[0]-=12
    if(e.key==='ArrowLeft') position[0]+=12
    position[1]=Math.max(-75,Math.min(75,position[1]+(e.key==='ArrowUp'?-12:e.key==='ArrowDown'?12:0)))
    render()
  })
  node.reset = (lon,lat)=>{position[0]=lon;position[1]=lat;render()}
  render()
}
