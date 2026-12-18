import { useMemo } from 'react'
import * as THREE from 'three'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Environment } from '@react-three/drei'
import TemperatureFieldPanel from './components/TemperatureFieldPanel'
import './App.css'

const SPAN_STATIONS = 32
const CHORD_SEGMENTS = 24

function createBladeGeometry() {
  const vertices = []
  const indices = []
  const pointsPerSection = CHORD_SEGMENTS * 2
  const firstY = -1.42
  const span = 2.84

  for (let station = 0; station <= SPAN_STATIONS; station += 1) {
    const s = station / SPAN_STATIONS
    const y = firstY + span * s
    const chord = 0.14 + 0.56 * (1 - s) ** 0.78
    const thicknessRatio = 0.17 - 0.065 * s
    const twist = -0.1 + 0.3 * s
    const centerX = -0.05 + 0.24 * s + 0.035 * Math.sin(Math.PI * s)
    const centerZ = 0.025 * Math.sin(Math.PI * s)
    const camberPeak = 0.03 + 0.035 * s
    const cosine = Math.cos(twist)
    const sine = Math.sin(twist)

    const addSurfacePoint = (u, side) => {
      const thicknessShape =
        5 * thicknessRatio * (
          0.2969 * Math.sqrt(u) -
          0.126 * u -
          0.3516 * u ** 2 +
          0.2843 * u ** 3 -
          0.1036 * u ** 4
        )
      const x = (u - 0.5) * chord
      const camber = camberPeak * 4 * u * (1 - u)
      const z = chord * (camber + side * thicknessShape)

      vertices.push(
        centerX + x * cosine + z * sine,
        y,
        centerZ - x * sine + z * cosine,
      )
    }

    // Trace the upper airfoil surface from leading edge to trailing edge.
    for (let point = 0; point <= CHORD_SEGMENTS; point += 1) {
      addSurfacePoint(point / CHORD_SEGMENTS, 1)
    }

    // Return along the lower surface, omitting the duplicated edge points.
    for (let point = CHORD_SEGMENTS - 1; point > 0; point -= 1) {
      addSurfacePoint(point / CHORD_SEGMENTS, -1)
    }
  }

  for (let station = 0; station < SPAN_STATIONS; station += 1) {
    for (let point = 0; point < pointsPerSection; point += 1) {
      const nextPoint = (point + 1) % pointsPerSection
      const currentStart = station * pointsPerSection
      const nextStart = (station + 1) * pointsPerSection
      const a = currentStart + point
      const b = currentStart + nextPoint
      const c = nextStart + nextPoint
      const d = nextStart + point

      indices.push(a, b, c, a, c, d)
    }
  }

  // Close the broad root and narrow tip with small end caps.
  const rootCenterIndex = vertices.length / 3
  vertices.push(-0.05, firstY, 0)
  const tipCenterIndex = vertices.length / 3
  vertices.push(0.19, firstY + span, 0)
  const tipStart = SPAN_STATIONS * pointsPerSection

  for (let point = 0; point < pointsPerSection; point += 1) {
    const nextPoint = (point + 1) % pointsPerSection
    indices.push(rootCenterIndex, nextPoint, point)
    indices.push(tipCenterIndex, tipStart + point, tipStart + nextPoint)
  }

  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  geometry.computeBoundingSphere()
  return geometry
}

function TurbineBlade() {
  const bladeGeometry = useMemo(() => createBladeGeometry(), [])

  return (
    <group rotation={[0, 0, -0.08]}>
      <mesh geometry={bladeGeometry} castShadow receiveShadow>
        <meshPhysicalMaterial
          color="#9fb9cc"
          metalness={0.72}
          roughness={0.27}
          clearcoat={0.35}
          clearcoatRoughness={0.24}
        />
      </mesh>
    </group>
  )
}

function App() {
  return (
    <main className="app">
      <header className="topbar">
        <h1>AeroTwin</h1>
        <span>THERMAL DIGITAL TWIN</span>
      </header>

      <section className="workspace">
        <div className="heading">
          <p>PROJECT / VISUALIZATION</p>
          <h2>3D Turbine Blade Model</h2>
          <span>Simplified geometry preview · Thermal simulation is under development</span>
        </div>

        <div className="canvas-container">
          <Canvas camera={{ position: [3.4, 1.7, 5.8], fov: 38 }} dpr={[1, 1.5]}>
            <hemisphereLight args={['#dcecff', '#0a1422', 1.05]} />
            <ambientLight intensity={0.35} />
            <directionalLight position={[-4, 5, 4]} intensity={2.2} color="#e5f2ff" />
            <directionalLight position={[4, 1, -4]} intensity={1.1} color="#72a8d1" />
            <TurbineBlade />
            <OrbitControls
              enableDamping
              enablePan
              mouseButtons={{
                LEFT: 0,
                MIDDLE: 1,
                RIGHT: 2,
              }}
            />
            <Environment preset="studio" />
          </Canvas>
        </div>
        <TemperatureFieldPanel />
        <p className="hint">Drag to rotate · Scroll to zoom · Right-drag to pan</p>
      </section>
    </main>
  )
}

export default App
