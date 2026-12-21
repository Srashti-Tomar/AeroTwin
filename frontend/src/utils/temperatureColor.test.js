import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import * as THREE from 'three'

import {
  temperatureToColor,
  createTemperatureMaterial,
} from './temperatureColor.js'

describe('temperatureToColor', () => {
  it('maps minimum temperature to blue', () => {
    const color = temperatureToColor(0, 0, 100)

    assert.equal(color.getHexString(), '0000ff')
  })

  it('maps maximum temperature to red', () => {
    const color = temperatureToColor(100, 0, 100)

    assert.equal(color.getHexString(), 'ff0000')
  })

  it('maps middle temperature to a green shade', () => {
    const color = temperatureToColor(50, 0, 100)

    assert.ok(color.g > color.r)
    assert.ok(color.g > color.b)
  })

  it('clamps values outside the temperature range', () => {
    const below = temperatureToColor(-10, 0, 100)
    const above = temperatureToColor(110, 0, 100)

    assert.equal(below.getHexString(), '0000ff')
    assert.equal(above.getHexString(), 'ff0000')
  })

  it('rejects an invalid temperature range', () => {
    assert.throws(
      () => temperatureToColor(50, 100, 0),
      RangeError,
    )
  })
})

describe('createTemperatureMaterial', () => {
  it('creates a vertex-colored physical material', () => {
    const material = createTemperatureMaterial()

    assert.ok(material instanceof THREE.MeshPhysicalMaterial)
    assert.equal(material.vertexColors, true)

    material.dispose()
  })
})