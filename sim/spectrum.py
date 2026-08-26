import numpy as np


def get_k_vector(res, size):
    kx = 2 * np.pi * np.fft.fftfreq(res[0])
    ky = 2 * np.pi * np.fft.fftfreq(res[1])
    kx = kx * res[0] / size[0]
    ky = ky * res[1] / size[1]
    dkx = 2 * np.pi * res[0] / size[0]
    dky = 2 * np.pi * res[1] / size[1]
    assert np.abs(dkx - dky) < 1e-5, "dx != dy"
    kx, ky = np.meshgrid(kx, ky, indexing="ij")
    dk = 2 * np.pi / np.max(size)
    kmag = np.sqrt(kx * kx + ky * ky)
    kmag[0, 0] = 1e-12
    return kx, ky, dk, kmag


def phillips_spectrum(res, wind, A, size, g=9.8):
    kx, ky, dk, kmag = get_k_vector(res, size)

    wind = np.array(wind)
    wind_dir = wind / np.linalg.norm(wind)
    l = np.sum(wind * wind) / g
    k2 = kx * kx + ky * ky + 1e-8
    k = np.sqrt(k2)
    kdw = kx * wind_dir[0] / k + ky * wind_dir[1] / k
    h0 = A * np.exp(-1 / (k2 * l * l)) / (k2 * k2) * kdw * kdw

    # damping
    l_ = np.max(size) / 1000
    h0 *= np.exp(-k2 * l_ * l_)

    r = np.random.normal(0, 1, res)
    i = np.random.normal(0, 1, res)
    phi = r + i * 1j
    h0 = np.sqrt(h0 / 2) * phi

    # There is a 1/N^2 factor in the ifft2
    h0 = h0 * res[0] * res[1]

    return h0


def get_wave_spectrum(kmag, g=9.81, depth=-1):
    if depth > 0:
        hk = kmag * depth
        w = np.sqrt(g * kmag * np.tanh(hk))
        w[0, 0] = 1e-12
        dwdk = g * (np.tanh(hk) + hk / np.square(np.cosh(hk))) / (2.0 * w)
    else:
        w = np.sqrt(g * kmag)
        w[0, 0] = 1e-12
        dwdk = g / (2 * w)
    return w, dwdk


def spec2conv(spec, shift=True):
    kernel = np.fft.ifft2(spec).real
    if shift:
        kernel = np.fft.fftshift(kernel)[::-1, ::-1]
    return kernel


def get_f_spec(w):
    return -w * w


def get_v_spec(kx, ky, kmag):
    fx = kx / kmag
    fy = ky / kmag
    fx = 1j * fx
    fy = 1j * fy
    return fx, fy


def get_d_spec(kmag, depth):
    f = np.exp(-kmag * depth)
    return f


# https://github.com/blackencino/EncinoWaves
def alpha_beta_spectrum(A, B, w, wm, g=9.8):
    return A * np.square(g) / np.power(w, 5.0) * np.exp(-B * np.power(wm / w, 4.0))


def pierson_moskowitz_spectrum(w, windspeed, g=9.8):
    wm = 0.87 * g / windspeed
    s = alpha_beta_spectrum(8.1e-3, 1.291, w, wm, g=g)
    return s


def get_initial_state(s, dk, kmag, dwdk, res):
    s = s * dwdk * dk * dk / kmag
    r = np.random.normal(0.0, 1.0, res)
    h0 = np.sqrt(np.abs(s * 2.0)) * r
    r = np.random.uniform(0.0, 2.0 * np.pi, res)
    phase = np.cos(r) + 1j * np.sin(r)
    h0 = h0 * phase
    h0 *= res[0] * res[1]

    return h0


def jonswaps_spectrum(w, windspeed, fetch, g=9.8):
    r = np.random.normal(3.3, np.sqrt(0.67))
    gamma = np.clip(r, 1.0, 6.0)
    dfetch = np.abs(g * fetch / np.square(windspeed))
    alpha = 0.076 * np.power(dfetch, -0.22)
    wm = 2.0 * np.pi * 3.5 * abs(g / windspeed) * np.power(dfetch, -0.33)

    sigma = np.where(w <= wm, 0.07, 0.09)
    peak_sharpening = np.power(gamma, np.exp(-np.square((w - wm) / (sigma * wm)) / 2.0))
    return peak_sharpening * alpha_beta_spectrum(alpha, 1.25, w, wm, g=g)


def tma_spectrum(w, windspeed, fetch, depth=100.0, g=9.8):
    kd_gain = np.sqrt(depth / g)

    wh = w * kd_gain
    kitaigorodskii_depth = 0.5 + 0.5 * np.tanh(1.8 * (wh - 1.125))

    return kitaigorodskii_depth * jonswaps_spectrum(w, windspeed, fetch, g=g)


def numerically_integrate(func, a, b, n):
    nf = float(n)
    h = (b - a) / nf
    x = np.linspace(a + h, b - h, n - 1)
    sum_val = np.sum(func(x), axis=-1)
    return h * (
        np.squeeze((func(np.array([a])) / 2) + (func(np.array([b])) / 2)) + sum_val
    )


def swell_shape(w, wm, swell_amount):
    return 16.1 * np.tanh(wm / w) * np.square(swell_amount)


def swell_func(theta, w, wm, swell_amount):
    shape = swell_shape(w, wm, swell_amount)
    return np.power(np.abs(np.cos(theta / 2.0)), 2.0 * shape)


def normalized_swell_directional_product(theta, A, B):
    def product(x):
        return A(x) * B(x)

    denom = numerically_integrate(product, -np.pi / 2, np.pi / 2, 36)
    return product(theta) / denom


def modal_angular_frequency_jonswap(g, windspeed, fetch):
    dfetch = g * fetch / np.square(windspeed)
    return 2.0 * np.pi * 3.5 * (g / windspeed) * np.power(dfetch, -0.33)


def donelan_banner_directional_spreading(w, theta, windspeed, fetch, g, swell=0.0):
    modal_angular_frequency = modal_angular_frequency_jonswap(g, windspeed, fetch)
    w_wm = w / modal_angular_frequency
    betas = np.zeros_like(w)
    betas = np.where(w_wm < 0.95, 2.61 * np.power(w_wm, 1.3), betas)
    betas = np.where((w_wm >= 0.95) & (w_wm < 1.6), 2.28 * np.power(w_wm, -1.3), betas)
    expo = -0.4 + 0.8393 * np.exp(-0.567 * np.log(np.square(w_wm)))
    betas = np.where(w_wm >= 1.6, np.power(10, expo), betas)

    def sech(x):
        return 1.0 / np.cosh(x)

    def A(x):
        if len(x.shape) == 1:
            return swell_func(x, w[:, :, np.newaxis], modal_angular_frequency, swell)
        elif len(x.shape) == 2:
            return swell_func(x, w, modal_angular_frequency, swell)

    def B(x):
        if len(x.shape) == 1:
            return np.square(sech(betas[:, :, np.newaxis] * x))
        elif len(x.shape) == 2:
            return np.square(sech(betas * x))

    if swell >= 0.0:
        return normalized_swell_directional_product(theta, A, B)
    else:
        integral = (np.tanh(betas * np.pi) - np.tanh(-betas * np.pi)) / betas
        d = B(theta) / integral
        f = np.clip(-swell, 0.0, 1.0)
        return d * (1.0 - f) + f * (1.0 / (2.0 * np.pi))


def mitsuyasu_directional_spreading(w, theta, windspeed, fetch, g, swell=0.0):
    from scipy.special import gamma

    modal_angular_frequency = modal_angular_frequency_jonswap(g, windspeed, fetch)
    modal_shape = 11.5 * np.power(modal_angular_frequency * windspeed / g, -2.5)
    modal_celerity = g / modal_angular_frequency

    shape_bias = np.zeros_like(w)
    if swell >= 0.0:
        shape_bias = swell_shape(w, modal_angular_frequency, swell)

    shape_exp = -2.5
    shape_exp = np.where(w <= modal_angular_frequency, 5.0, shape_exp)
    shape = modal_shape * np.power(w / modal_angular_frequency, shape_exp)

    shape += shape_bias

    factor_A = np.power(2.0, (2.0 * shape) - 1.0) / np.pi
    factor_B = np.square(gamma(shape + 1.0)) / gamma(2.0 * shape + 1.0)
    factor_C = np.power(np.abs(np.cos(theta / 2.0)), 2.0 * shape)
    if swell >= 0.0:
        return factor_A * factor_B * factor_C
    else:
        d = factor_A * factor_B * factor_C
        f = np.clip(-swell, 0.0, 1.0)
        return d * (1.0 - f) + f * (1.0 / (2.0 * np.pi))


def hasselmann_directional_spreading(w, theta, windspeed, fetch, g, swell=0.0):
    from scipy.special import gamma

    modal_angular_frequency = modal_angular_frequency_jonswap(g, windspeed, fetch)
    modal_celerity = g / modal_angular_frequency
    windspeed_celerity = windspeed / modal_celerity

    shape_bias = np.zeros_like(w)
    if swell >= 0.0:
        shape_bias = swell_shape(w, modal_angular_frequency, swell)

    shape = np.where(
        w > modal_angular_frequency,
        9.77
        * np.power(
            w / modal_angular_frequency, -2.33 - (1.45 * (windspeed_celerity - 1.17))
        ),
        6.97 * np.power(w / modal_angular_frequency, 4.06),
    )
    shape += shape_bias

    factor_A = np.power(2.0, (2.0 * shape) - 1.0) / np.pi
    factor_B = np.square(gamma(shape + 1.0)) / gamma(2.0 * shape + 1.0)
    factor_C = np.power(np.abs(np.cos(theta / 2.0)), 2.0 * shape)

    if swell >= 0.0:
        return factor_A * factor_B * factor_C
    else:
        d = factor_A * factor_B * factor_C
        f = np.clip(-swell, 0.0, 1.0)
        return d * (1.0 - f) + f * (1.0 / (2.0 * np.pi))


def get_G0_spec(kmag, depth):
    """Linear Dirichlet-to-Neumann operator: G0(k) = |k|*tanh(|k|*d)"""
    G0 = kmag * np.tanh(kmag * depth)
    G0[0, 0] = 0.0
    return G0


def get_G0_inv_spec(kmag, depth):
    """Regularized inverse of G0 for recovering psi from v"""
    G0 = kmag * np.tanh(kmag * depth)
    G0_inv = np.zeros_like(G0)
    mask = G0 > 1e-12
    G0_inv[mask] = 1.0 / G0[mask]
    return G0_inv


def pos_cos_squared_directional_spreading(w, theta, windspeed, fetch, g, swell=0.0):
    modal_angular_frequency = modal_angular_frequency_jonswap(g, windspeed, fetch)

    def A(x):
        if len(x.shape) == 1:
            return swell_func(x, w[:, :, np.newaxis], modal_angular_frequency, swell)
        elif len(x.shape) == 2:
            return swell_func(x, w, modal_angular_frequency, swell)

    def B(x):
        return np.where(
            (x < -np.pi * 0.5) | (x > np.pi * 0.5), 0.0, np.square(np.cos(x))
        )

    return normalized_swell_directional_product(theta, A, B)
