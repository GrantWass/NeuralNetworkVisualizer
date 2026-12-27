import {
  ACTIVATION_FUNCTIONS,
  DATASETS,
  DATASET_DEFAULTS,
  MAX_EPOCHS_PER_CLICK,
  MAX_HIDDEN_LAYERS,
  maxNodes,
} from "@/components/network/static/constants";

/** A simulator configuration that can be carried in a link, e.g. /?data=xor&layers=4&act=tanh&lr=0.3 */
export interface NetworkSetup {
  dataset: string;
  hiddenLayers: number[];
  activations: string[];
  learningRate: number;
  /** Epochs per click of Train. */
  epochs: number;
}

const DATA_PARAM = "data";

/** Whether a query string names a setup, so the page should open on it instead of the welcome tour. */
export function hasSetup(search: string): boolean {
  return parseSetup(search) !== null;
}

export function setupPath(setup: NetworkSetup): string {
  const params = [
    `${DATA_PARAM}=${setup.dataset}`,
    `layers=${setup.hiddenLayers.join("-")}`,
    `act=${setup.activations.join("-")}`,
    // The server rejects a rate of 0, so a slider left there falls back to the dataset's default
    ...(setup.learningRate > 0 ? [`lr=${Number(setup.learningRate.toFixed(2))}`] : []),
    ...(setup.epochs > 1 ? [`epochs=${setup.epochs}`] : []),
  ];
  return `/?${params.join("&")}`;
}

const wholeNumber = (text: string) => (/^\d{1,4}$/.test(text) ? Number(text) : NaN);

/**
 * Read a setup from a query string. Links get edited by hand and mangled by course sites, so
 * anything out of range falls back to the dataset's default. Null when no known dataset is named.
 */
export function parseSetup(search: string): NetworkSetup | null {
  const params = new URLSearchParams(search);
  const dataset = params.get(DATA_PARAM) ?? "";
  if (!DATASETS.includes(dataset)) return null;
  const defaults = DATASET_DEFAULTS[dataset];

  const sizes = (params.get("layers") ?? "").split("-").map(wholeNumber);
  const validSizes =
    sizes.length <= MAX_HIDDEN_LAYERS && sizes.every((n) => n >= 1 && n <= maxNodes(dataset));
  const hiddenLayers = validSizes ? sizes : [...defaults.hiddenLayers];

  const named = (params.get("act") ?? "").split("-");
  const activations = hiddenLayers.map((_, i) =>
    ACTIVATION_FUNCTIONS.includes(named[i]) ? named[i] : defaults.activations[0],
  );

  const rate = Number(params.get("lr"));
  const epochs = wholeNumber(params.get("epochs") ?? "");
  return {
    dataset,
    hiddenLayers,
    activations,
    learningRate: rate >= 0.01 && rate <= 1 ? rate : defaults.learningRate,
    epochs: epochs >= 1 && epochs <= MAX_EPOCHS_PER_CLICK ? epochs : 1,
  };
}
