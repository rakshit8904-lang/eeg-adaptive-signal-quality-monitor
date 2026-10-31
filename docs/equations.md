# Core equations

DSB-SC: `s(t) = m(t) A_c cos(2 pi f_c t)`.

Controlled channel: `r(t) = s(t) + sum_k A_k cos(2 pi f_k t + phi_k)`. The three tones are applied to the payload only; this project version does not add AWGN.

SIR: `10 log10(mean(s^2) / mean(i^2))`, where `i` is the sum of the known simulated interferers.

Coherent detection: multiply by `2 cos(2 pi (f_c + df_hat)t + phi_hat)` and low-pass filter. The factor 2 compensates the baseband factor 1/2 from cosine multiplication.

Pilot phase model: analytic phase is approximated by `theta(t) = 2 pi (f_c + df)t + phi`; linear regression estimates the slope and intercept from the received pilot samples.

Reference-assisted scalar gain: `g_hat = dot(m, y) / dot(y, y)`, minimizing `||m - g y||^2`. This requires clean reference `m` and is not a receiver-only feature.

PDE diffusion: `u_i^(k+1) = u_i^k + r (u_(i+1)^k - 2u_i^k + u_(i-1)^k)`, with `0 <= r <= 0.5`. Its discrete Fourier response after K steps is `H(f) = [1 - 4r sin^2(pi f/fs)]^K`.
