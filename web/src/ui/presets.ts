// Starting molecules; coordinates in angstrom.
export interface Preset {
  id: string;
  name: string;
  charge: number;
  mult: number;
  atoms: [number, number, number, number][];
}
const ring = (Z: number, n: number, r: number, z: number, turn = 0): [number, number, number, number][] =>
  Array.from({ length: n }, (_, k) => {
    const t = (2 * Math.PI * k) / n + turn;
    return [Z, Math.round(r * Math.cos(t) * 1e4) / 1e4, Math.round(r * Math.sin(t) * 1e4) / 1e4, z];
  });

export const PRESETS: readonly Preset[] = [
  { id: "h2o", name: "Water", charge: 0, mult: 1, atoms: [[8, 0, 0, 0.119], [1, 0, 0.7572, -0.4763], [1, 0, -0.7572, -0.4763]] },
  { id: "h2", name: "Hydrogen", charge: 0, mult: 1, atoms: [[1, 0, 0, -0.356], [1, 0, 0, 0.356]] },
  { id: "hehp", name: "Helium hydride cation", charge: 1, mult: 1, atoms: [[2, 0, 0, -0.387], [1, 0, 0, 0.387]] },
  { id: "lih", name: "Lithium hydride", charge: 0, mult: 1, atoms: [[3, 0, 0, -0.755], [1, 0, 0, 0.755]] },
  { id: "hf", name: "Hydrogen fluoride", charge: 0, mult: 1, atoms: [[9, 0, 0, -0.478], [1, 0, 0, 0.478]] },
  { id: "beh2", name: "Beryllium hydride", charge: 0, mult: 1, atoms: [[4, 0, 0, 0], [1, 0, 0, 1.291], [1, 0, 0, -1.291]] },
  { id: "nh3", name: "Ammonia", charge: 0, mult: 1, atoms: [[7, 0, 0, 0.12], ...ring(1, 3, 0.947, -0.3)] },
  { id: "ch4", name: "Methane", charge: 0, mult: 1, atoms: [[6, 0, 0, 0], [1, 0.625, 0.625, 0.625], [1, -0.625, -0.625, 0.625], [1, 0.625, -0.625, -0.625], [1, -0.625, 0.625, -0.625]] },
  { id: "n2", name: "Nitrogen", charge: 0, mult: 1, atoms: [[7, 0, 0, -0.567], [7, 0, 0, 0.567]] },
  { id: "co", name: "Carbon monoxide", charge: 0, mult: 1, atoms: [[6, 0, 0, -0.573], [8, 0, 0, 0.573]] },
  { id: "hcn", name: "Hydrogen cyanide", charge: 0, mult: 1, atoms: [[1, 0, 0, -1.62], [6, 0, 0, -0.55], [7, 0, 0, 0.603]] },
  { id: "h2co", name: "Formaldehyde", charge: 0, mult: 1, atoms: [[6, 0, 0, -0.53], [8, 0, 0, 0.687], [1, 0, 0.926, -1.125], [1, 0, -0.926, -1.125]] },
  { id: "c2h2", name: "Acetylene", charge: 0, mult: 1, atoms: [[6, 0, 0, -0.584], [6, 0, 0, 0.584], [1, 0, 0, -1.649], [1, 0, 0, 1.649]] },
  { id: "c2h4", name: "Ethylene", charge: 0, mult: 1, atoms: [[6, 0, 0, -0.653], [6, 0, 0, 0.653], [1, 0, 0.916, -1.229], [1, 0, -0.916, -1.229], [1, 0, 0.916, 1.229], [1, 0, -0.916, 1.229]] },
  { id: "oh", name: "Hydroxyl radical", charge: 0, mult: 2, atoms: [[8, 0, 0, -0.507], [1, 0, 0, 0.507]] },
  { id: "ch3", name: "Methyl radical", charge: 0, mult: 2, atoms: [[6, 0, 0, 0], ...ring(1, 3, 1.078, 0)] },
  { id: "o2", name: "Oxygen, triplet", charge: 0, mult: 3, atoms: [[8, 0, 0, -0.609], [8, 0, 0, 0.609]] },
];
