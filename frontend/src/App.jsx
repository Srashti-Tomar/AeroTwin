import { useEffect, useMemo, useState } from 'react'
import * as THREE from 'three'
import {
  temperatureToColor,
  createTemperatureMaterial,
} from './utils/temperatureColor'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Environment } from '@react-three/drei'
import TemperatureFieldPanel from './components/TemperatureFieldPanel'
import './App.css'

const SPAN_STATIONS = 32
const CHORD_SEGMENTS = 24
function interpolateTemperature(volume, x, y, z) {
  const { temperature } = volume
  const size = volume.metadata.grid_size

  const gx = THREE.MathUtils.clamp(x, 0, 1) * (size - 1)
  const gy = THREE.MathUtils.clamp(y, 0, 1) * (size - 1)
  const gz = THREE.MathUtils.clamp(z, 0, 1) * (size - 1)

  const x0 = Math.floor(gx)
  const y0 = Math.floor(gy)
  const z0 = Math.floor(gz)

  const x1 = Math.min(x0 + 1, size - 1)
  const y1 = Math.min(y0 + 1, size - 1)
  const z1 = Math.min(z0 + 1, size - 1)

  const tx = gx - x0
  const ty = gy - y0
  const tz = gz - z0

  const c000 = temperature[z0][y0][x0]
  const c100 = temperature[z0][y0][x1]
  const c010 = temperature[z0][y1][x0]
  const c110 = temperature[z0][y1][x1]
  const c001 = temperature[z1][y0][x0]
  const c101 = temperature[z1][y0][x1]
  const c011 = temperature[z1][y1][x0]
  const c111 = temperature[z1][y1][x1]

  const c00 = THREE.MathUtils.lerp(c000, c100, tx)
  const c10 = THREE.MathUtils.lerp(c010, c110, tx)
  const c01 = THREE.MathUtils.lerp(c001, c101, tx)
  const c11 = THREE.MathUtils.lerp(c011, c111, tx)

  const c0 = THREE.MathUtils.lerp(c00, c10, ty)
  const c1 = THREE.MathUtils.lerp(c01, c11, ty)

  return THREE.MathUtils.lerp(c0, c1, tz)
}

function createThermalBladeGeometry(volume) {
  const geometry = createBladeGeometry()
  geometry.computeBoundingBox()

  const bounds = geometry.boundingBox
  const positions = geometry.attributes.position
  const colors = new Float32Array(positions.count * 3)

  const values = volume.temperature.flat(2)
  const minTemperature = Math.min(...values)
  const maxTemperature = Math.max(...values)

  const point = new THREE.Vector3()

  for (let i = 0; i < positions.count; i += 1) {
    point.fromBufferAttribute(positions, i)

    const x = (point.x - bounds.min.x) / (bounds.max.x - bounds.min.x)
    const y = (point.y - bounds.min.y) / (bounds.max.y - bounds.min.y)
    const z = (point.z - bounds.min.z) / (bounds.max.z - bounds.min.z)

    const temperature = interpolateTemperature(volume, x, y, z)

    const color = temperatureToColor(
      temperature,
      minTemperature,
      maxTemperature,
    )

    color.toArray(colors, i * 3)
  }

  geometry.setAttribute(
    'color',
    new THREE.BufferAttribute(colors, 3),
  )

  return geometry
}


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
  const [volume, setVolume] = useState(null)

  useEffect(() => {
    let cancelled = false

    fetch('/data/model-temperature-volume.json')
      .then((response) => {
        if (!response.ok) {
          throw new Error('Failed to load temperature volume.')
        }
        return response.json()
      })
      .then((data) => {
        if (!cancelled) {
          setVolume(data)
          console.log('3D model temperature volume loaded.')
        }
      })
      .catch((error) => {
        console.error('Temperature volume loading error:', error)
      })

    return () => {
      cancelled = true
    }
  }, [])

  const bladeGeometry = useMemo(
    () =>
      volume
        ? createThermalBladeGeometry(volume)
        : createBladeGeometry(),
    [volume],
  )

  const bladeMaterial = useMemo(
    () =>
      volume
        ? createTemperatureMaterial()
        : new THREE.MeshPhysicalMaterial({
            color: '#9fb9cc',
            metalness: 0.72,
            roughness: 0.27,
            clearcoat: 0.35,
            clearcoatRoughness: 0.24,
          }),
    [volume],
  )

  return (
    <group rotation={[0, 0, -0.08]}>
      <mesh
        geometry={bladeGeometry}
        material={bladeMaterial}
        castShadow
        receiveShadow
      />
    </group>
  )
}



function TemperatureLegend() {
  const [range, setRange] = useState(null)

  useEffect(() => {
    fetch('/data/model-temperature-volume.json')
      .then((response) => {
        if (!response.ok) throw new Error('Volume unavailable')
        return response.json()
      })
      .then((data) => {
        const values = data.temperature.flat(2)
        setRange({
          min: Math.min(...values),
          max: Math.max(...values),
        })
      })
      .catch((error) => console.error(error))
  }, [])

  if (!range) return null

  return (
    <div style={{
      maxWidth: '420px',
      margin: '20px auto',
      padding: '16px',
      background: '#101c2b',
      border: '1px solid #294057',
      borderRadius: '12px',
      color: '#e5f2ff',
    }}>
      <strong>Predicted Temperature Scale</strong>
      <div style={{
        height: '14px',
        margin: '14px 0 8px',
        borderRadius: '8px',
        background: 'linear-gradient(to right, blue, lime, yellow, red)',
      }} />
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        fontSize: '13px',
      }}>
        <span>Min: {range.min.toFixed(6)}</span>
        <span>Max: {range.max.toFixed(6)}</span>
      </div>
      <p style={{ fontSize: '11px', color: '#9fb9cc', marginBottom: 0 }}>
        Dimensionless · Trained TemperatureMLP · t = 0.2
      </p>
    </div>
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
        <TemperatureLegend />
        <TemperatureFieldPanel />
        <p className="hint">Drag to rotate · Scroll to zoom · Right-drag to pan</p>
      </section>
    </main>
  )
}

export default App
