import {
  BlackScholesMertonSolver,
  blackScholesMerton,
  blackScholesMertonPrice,
  impliedVolatility,
} from "../src/applications/black-scholes-merton/index.ts";
import type { BlackScholesInput } from "../src/applications/black-scholes-merton/index.ts";

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

const count = Math.max(1000, Number(process.argv[2] ?? 100_000));
const random = seeded(0xa17);

const inputs: BlackScholesInput[] = [];
for (let index = 0; index < count; index++) {
  inputs.push({
    spot: 40 + random() * 160,
    strike: 80 + random() * 40,
    rate: 0.01 + random() * 0.08,
    volatility: 0.05 + random() * 0.7,
    time: 0.05 + random() * 2,
    dividendYield: random() * 0.03,
    type: index % 2 === 0 ? "call" : "put",
  });
}

const priceMs = milliseconds(() => {
  for (const input of inputs) {
    blackScholesMertonPrice(input);
  }
});
const greeksMs = milliseconds(() => {
  for (const input of inputs) {
    blackScholesMerton(input);
  }
});

const sample = inputs.slice(0, Math.min(2000, inputs.length));
const targets = sample.map((input) => {
  const price = blackScholesMertonPrice(input);
  return { input, price };
});
let converged = 0;
const ivMs = milliseconds(() => {
  for (const { input, price } of targets) {
    const result = impliedVolatility(price, input);
    if (result.converged) {
      converged++;
    }
  }
});

const solver = new BlackScholesMertonSolver();
for (let index = 0; index < Math.min(512, inputs.length); index++) {
  solver.addPosition(`p${index}`, inputs[index] as BlackScholesInput, (index % 5) - 2 || 1);
}
let book = solver.portfolioGreeks();
const bookMs = milliseconds(() => {
  for (let repeat = 0; repeat < 100; repeat++) {
    book = solver.portfolioGreeks();
  }
});

console.log(
  `Black-Scholes-Merton benchmark: ${count} options`,
);
console.log(
  `price ${priceMs.toFixed(1)}ms (${(count / (priceMs / 1000) / 1e6).toFixed(2)} Mopt/s) valid=${Number.isFinite(blackScholesMertonPrice(inputs[0] as BlackScholesInput))}`,
);
console.log(
  `greeks ${greeksMs.toFixed(1)}ms (${(count / (greeksMs / 1000) / 1e6).toFixed(2)} Mopt/s) delta=${blackScholesMerton(inputs[0] as BlackScholesInput).delta.toFixed(6)}`,
);
console.log(
  `impliedVol ${ivMs.toFixed(1)}ms ${converged}/${targets.length} converged (${(targets.length / (ivMs / 1000)).toFixed(0)} opt/s)`,
);
console.log(
  `portfolio ${solver.size} positions x100 ${bookMs.toFixed(1)}ms delta=${book.delta.toFixed(2)} price=${book.price.toFixed(2)} valid=${solver.validate() === true}`,
);
