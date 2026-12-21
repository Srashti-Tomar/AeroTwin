import * as THREE from 'three'

/**
 * Map temperature to a blue-green-yellow-red gradient.
 */
export function temperatureToColor(value, min = 0, max = 1) {
  if (
    !Number.isFinite(value) ||
    !Number.isFinite(min) ||
    !Number.isFinite(max) ||
    max <= min
  ) {
    throw new RangeError('Expected finite values with max greater than min.')
  }

  const normalized = THREE.MathUtils.clamp(
    (value - min) / (max - min),
    0,
    1,
  )

  const color = new THREE.Color()

  if (normalized <= 1 / 3) {
    color.setRGB(
      0,
      normalized * 3,
      1 - normalized * 3,
    )
  } else if (normalized <= 2 / 3) {
    const progress = (normalized - 1 / 3) * 3

    color.setRGB(
      progress,
      1,
      0,
    )
  } else {
    const progress = (normalized - 2 / 3) * 3

    color.setRGB(
      1,
      1 - progress,
      0,
    )
  }

  return color
}

/**
 * Create a material that accepts per-vertex temperature colors.
 */
export function createTemperatureMaterial() {
  return new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    metalness: 0.35,
    roughness: 0.4,
    clearcoat: 0.25,
  })
}