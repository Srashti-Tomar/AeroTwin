
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Environment } from '@react-three/drei'
import './App.css'

function TurbineBlade() {
  return (
    <group rotation={[0, 0, -0.25]}>
      {/* Blade root */}
      <mesh position={[0, -1.1, 0]}>
        <boxGeometry args={[0.55, 0.65, 0.22]} />
        <meshStandardMaterial color="#64748b" metalness={0.7} roughness={0.3} />
      </mesh>

      {/* Main blade body - temporary simplified geometry */}
      <mesh position={[0, 0.15, 0]} rotation={[0, 0, -0.12]}>
        <boxGeometry args={[0.32, 2.0, 0.12]} />
        <meshStandardMaterial
          color="#38bdf8"
          metalness={0.65}
          roughness={0.25}
        />
      </mesh>

      {/* Blade tip */}
      <mesh position={[-0.12, 1.25, 0]}>
        <coneGeometry args={[0.16, 0.35, 4]} />
        <meshStandardMaterial color="#7dd3fc" metalness={0.6} roughness={0.3} />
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
          <span>Initial geometry preview · Thermal simulation coming next</span>
        </div>

        <div className="canvas-container">
          <Canvas camera={{ position: [3, 2, 5], fov: 45 }}>
            <ambientLight intensity={1.2} />
            <directionalLight position={[5, 5, 5]} intensity={2} />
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

        <p className="hint">Drag to rotate · Two-finger scroll to zoom · Right-drag to pan</p>
      </section>
    </main>
  )
}

export default App
