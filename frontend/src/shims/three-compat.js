// Compatibility shim for packages (such as globe.gl / three-render-objects)
// that import `Timer` from `'three'` when using three@0.174.x (where Timer lives in examples/jsm/misc/Timer.js).
export * from 'three-core'
export { Timer } from 'three/examples/jsm/misc/Timer.js'
