export const NFL = 64;           // fluid grid
export const BAND_EDGES = [30, 100, 250, 600, 1500, 4000, 12000];  // Hz → 6 bands
export const SHELLS = [2, 3, 5, 7, 10, 14];                         // band b forces |k| ≈ SHELLS[b]
export const BAND_NAMES = ['sub', 'bass', 'low-mid', 'mid', 'presence', 'air'];

export const VORTEX_MAX = Math.floor(NFL / 3), CLUSTER_MAX = 28;
export const FR = 50;   // music-feature frames per second (Studio)
