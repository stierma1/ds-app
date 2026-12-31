# Application Write-ups

One document per application module (Phase 8 of the roadmap). Each write-up
explains the use case, states the problem precisely, walks through how the
problem is solved, lists the parts it composes, and names the data used to
validate and benchmark it. A1-A17 are implemented under `src/applications/ip-router/`,
`src/applications/packet-classifier/`, `src/applications/web-graph/`,
`src/applications/layout/`, `src/applications/floorplan/`,
`src/applications/graphics/`, `src/applications/gis/`,
`src/applications/collision/`, `src/applications/computational-geometry/`,
`src/applications/text-retrieval/`, `src/applications/image/`,
`src/applications/data-mining/`, `src/applications/compression/`,
`src/applications/route-planning/`, `src/applications/caching-simulation/`,
`src/applications/npc-crowd-pathfinding/`, and
`src/applications/black-scholes-merton/` with their API contracts in those
modules' READMEs. A18 and A19 are proposed; their write-ups specify the planned
`src/applications/stereo-vision/` and `src/applications/image-matching/` APIs.

| # | Document | Module | Composes |
|---|----------|--------|----------|
| A1 | [IP Router Tables](./A01-ip-router.md) | `applications/ip-router` | 22, 26, 8 |
| A2 | [Packet Classification](./A02-packet-classification.md) | `applications/packet-classifier` | 22, 8, 24, 17 |
| A3 | [The Web as a Dynamic Graph](./A03-web-graph.md) | `applications/web-graph` | 3, 26, 29, 24 |
| A4 | [VLSI Layout](./A04-layout.md) | `applications/layout` | 16, 17, 20 |
| A5 | [Floorplan Representation](./A05-floorplan.md) | `applications/floorplan` | 2, 3, 27, 9 |
| A6 | [Computer Graphics](./A06-graphics.md) | `applications/graphics` | 19, 20, 15, 16, 2, 6 |
| A7 | [Geographic Information Systems](./A07-gis.md) | `applications/gis` | 20, 18, 16, 14, A9 |
| A8 | [Collision Detection](./A08-collision.md) | `applications/collision` | 20, 15, 18, 31, 1 |
| A9 | [Computational Geometry](./A09-computational-geometry.md) | `applications/computational-geometry` | 16, 15, 9, 6 |
| A10 | [Text Retrieval](./A10-text-retrieval.md) | `applications/text-retrieval` | 26, 22, 6, 15, 8, 35 |
| A11 | [Image Data Structures](./A11-image.md) | `applications/image` | 18, 24, 1, 20 |
| A12 | [Data Mining](./A12-data-mining.md) | `applications/data-mining` | 22, 8, 15, 20, 6, 24 |
| A13 | [Compression](./A13-compression.md) | `applications/compression` | 23, 1, 13, 22, 8 |
| A14 | [Route Planning](./A14-route-planning.md) | `applications/route-planning` | 3, 6, 36, 20 |
| A15 | [Caching and Simulation](./A15-caching-simulation.md) | `applications/caching-simulation` | 8, 1, 6, 12 |
| A16 | [Crowd Pathfinding for NPCs](./A16-npc-crowd-pathfinding.md) | `applications/npc-crowd-pathfinding` | 3, 6, 8, 15, 16, 18, 20, 29, 31, 33, 36 |
| A17 | [Black-Scholes-Merton Pricing and Greeks](./A17-black-scholes-merton.md) | `applications/black-scholes-merton` | 8, 39, 40 |
| A18 | [Stereo Vision and Feature Matching](./A18-stereo-feature-matching.md) (proposed) | `applications/stereo-vision` | 41, 42, 39, 15, 24, 17, 8, 6, A11 |
| A19 | [Image Matching](./A19-image-matching.md) (proposed) | `applications/image-matching` | 41, 39, 24, 8, 6 |

Applications A1 through A11 follow the Handbook's application chapters; A12
covers its remaining application chapter (data mining); A13, A14, A15, A16, and
A17 are implemented, with A15, A16, and A17 covering uses of the parts that the
book does not treat as a chapter. A16 implements crowd navigation on a static
map, and A17 uses the automatic-differentiation and numeric structures to price
options and compute their Greeks. A18 is proposed: a feature-matching and
dense stereo pipeline built on the Part 41 vision and Part 42 reconstruction
structures. A19 is proposed: an image-matching and ranking system that reuses
the Part 41 feature, descriptor, index, vocabulary, and Hough structures.

Every application module may define domain-specific structures, but each
must implement the common contract (`Container` where applicable,
`validate()`, and the shared error types) and build on the public APIs of the
parts it composes.
