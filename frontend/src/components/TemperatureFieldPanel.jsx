
import { useEffect, useState } from 'react'

function getTemperatureColor(value, min, max) {
  const normalized = max === min ? 0 : (value - min) / (max - min)
  const hue = 240 * (1 - normalized)

  return `hsl(${hue}, 85%, 52%)`
}

function TemperatureFieldPanel() {
  const [field, setField] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    async function loadTemperatureField() {
      try {
        const response = await fetch(
          '/data/sample-temperature-field.json',
        )

        if (!response.ok) {
          throw new Error(`Failed to load field: ${response.status}`)
        }

        const data = await response.json()
        setField(data)
      } catch (err) {
        setError(err.message || 'Unable to load temperature field.')
      }
    }

    loadTemperatureField()
  }, [])

  if (error) {
    return (
      <section className="temperature-panel">
        <h3>Temperature Field</h3>
        <p className="field-error">{error}</p>
      </section>
    )
  }

  if (!field) {
    return (
      <section className="temperature-panel">
        <h3>Temperature Field</h3>
        <p className="field-status">Loading temperature data...</p>
      </section>
    )
  }

  const values = field.temperature.flat()
  const min = Math.min(...values)
  const max = Math.max(...values)

  return (
    <section className="temperature-panel">
      <div className="field-heading">
        <div>
          <p className="field-eyebrow">THERMAL DATA / REFERENCE</p>
          <h3>Temperature Distribution</h3>
        </div>
        <span className="field-tag">SAMPLE FIELD</span>
      </div>

      <p className="field-description">
        Analytical heat-equation solution · Fixed spatial slice
      </p>

      <div
        className="heatmap"
        role="img"
        aria-label="Temperature heatmap of the analytical reference field"
        style={{
          gridTemplateColumns: `repeat(${field.x.length}, minmax(0, 1fr))`,
        }}
      >
        {field.temperature.flatMap((row, rowIndex) =>
          row.map((value, columnIndex) => (
            <div
              key={`${rowIndex}-${columnIndex}`}
              className="heatmap-cell"
              style={{ backgroundColor: getTemperatureColor(value, min, max) }}
              title={`x: ${field.x[columnIndex].toFixed(2)}, y: ${field.y[rowIndex].toFixed(2)}, T: ${value.toFixed(5)}`}
            />
          )),
        )}
      </div>

      <div className="heatmap-legend">
        <span>Cooler</span>
        <div className="legend-gradient" />
        <span>Warmer</span>
      </div>

      <div className="field-metadata">
        <span>Grid: {field.metadata.grid_size} × {field.metadata.grid_size}</span>
        <span>z: {field.metadata.z}</span>
        <span>t: {field.metadata.t}</span>
        <span>α: {field.metadata.alpha}</span>
      </div>

      <p className="field-note">
        Values are dimensionless. This is a synthetic reference field,
        not a live model prediction.
      </p>
    </section>
  )
}

export default TemperatureFieldPanel
