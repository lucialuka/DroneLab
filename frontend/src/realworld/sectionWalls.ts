import * as THREE from 'three'

export function surveySectionTop(seaLevel: number, bedTop: number, width: number, height: number): number {
  return Math.min(seaLevel, bedTop + Math.min(width, height) * 0.12)
}

/** Close the survey block along the exact perimeter of the rendered elevation grid.
 * Only the sampled surface is a collision target. The base is a display datum. */
export function sectionWalls(vertices: Float32Array, cols: number, rows: number,
  seaLevel: number, minZ: number, maxZ: number, width: number, height: number) {
  const group = new THREE.Group()
  group.name = 'BathymetrySection'
  const base = minZ - Math.max(2, Math.min(width, height) * .055)
  const cut = surveySectionTop(seaLevel, maxZ, width, height)
  const rock: number[] = [], water: number[] = [], edge: number[] = []
  const perimeter: number[] = []
  for (let c=0; c<cols-1; c++) perimeter.push(c)
  for (let r=0; r<rows-1; r++) perimeter.push((r+1)*cols-1)
  for (let c=cols-1; c>0; c--) perimeter.push((rows-1)*cols+c)
  for (let r=rows-1; r>0; r--) perimeter.push(r*cols)
  const quad = (target: number[], a: number[], b: number[], c: number[], d: number[]) =>
    target.push(...a,...b,...c,...a,...c,...d)
  perimeter.forEach((idx,i) => {
    const next = perimeter[(i+1)%perimeter.length]
    const [x,y,z] = vertices.subarray(3*idx,3*idx+3)
    const [u,v,w] = vertices.subarray(3*next,3*next+3)
    quad(rock, [x,y,z], [u,v,w], [u,base,w], [x,base,z])
    if (y >= cut && v >= cut) return
    const t = y === v ? 0 : THREE.MathUtils.clamp((cut-y)/(v-y),0,1)
    const crossX = x+(u-x)*t, crossZ = z+(w-z)*t
    const x1 = y < cut ? x : crossX, z1 = y < cut ? z : crossZ
    const x2 = v < cut ? u : crossX, z2 = v < cut ? w : crossZ
    quad(water,[x1,Math.min(y,cut),z1],[x2,Math.min(v,cut),z2],[x2,cut,z2],[x1,cut,z1])
    if (cut === seaLevel) edge.push(x1,seaLevel,z1,x2,seaLevel,z2)
  })
  const a=width/2, b=height/2
  quad(rock,[-a,base,b],[a,base,b],[a,base,-b],[-a,base,-b])
  function geometry(data: number[]) {
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position',new THREE.Float32BufferAttribute(data,3))
    return geo
  }
  const fraction = (maxZ-base) / Math.max(1,seaLevel-base)
  const stone = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: { low: {value:base}, span: {value:Math.max(1, maxZ-base)}, scale: {value: fraction} },
    vertexShader: `
      varying vec3 point;
      void main() {
        point = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader: `
      varying vec3 point;
      uniform float low;
      uniform float span;
      uniform float scale;
      void main() {
        float t = (point.y - low) / span;
        float strata = 0.5 + 0.5*sin(42.*t + 0.55*sin((point.x+point.z)*6./span));
        vec3 col = mix(vec3(.055,.105,.16), vec3(.25,.42,.50), clamp(t*scale,0.,1.));
        gl_FragColor = vec4(col*(.87 + .13*strata), 1.);
      }`,
  })
  const glass = new THREE.MeshBasicMaterial({color:0x40bfe1,side:THREE.DoubleSide,transparent:true,opacity:.105,depthWrite:false})
  const line = new THREE.LineBasicMaterial({color:0x72d9ef,transparent:true,opacity:.62,depthWrite:false})
  const pieces = [new THREE.Mesh(geometry(rock),stone),new THREE.Mesh(geometry(water),glass),
    new THREE.LineSegments(geometry(edge),line)]
  group.add(...pieces)
  group.visible = false
  return {group, dispose: () => pieces.forEach(p => { p.geometry.dispose(); p.material.dispose() })}
}
