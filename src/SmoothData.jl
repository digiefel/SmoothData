module SmoothData

export smoothdata

using LinearAlgebra

# NaN and missing values are skipped by every method (MATLAB's default "omitnan").
isvalid(y) = !ismissing(y) && !isnan(y)

# ============================================================================
# Helper: default_winsize
#
# Computes the default window size based on the length of the vector along
# the smoothing dimension and the provided smoothing factor. Ensures a minimum
# odd window size.
# ============================================================================
function default_winsize(len::Int, smoothingfactor::Float64)
    ws = max(3, round(Int, smoothingfactor * len))
    return isodd(ws) ? ws : ws + 1
end

# Median of a vector, sorting it in place.
function median!(x::AbstractVector{Float64})
    n = length(x)
    n == 0 && return NaN
    sort!(x)
    return isodd(n) ? x[(n+1)÷2] : (x[n÷2] + x[n÷2+1]) / 2
end

# ============================================================================
# Helper: window_bounds
#
# For each point i, the range lo[i]:hi[i] of points inside its window.
# As documented for MATLAB's smoothdata, the window around x[i] is [x[i] - k/2, x[i] + k/2).
# With x = 1:n this is k points: centred for odd k, k/2 before and k/2-1 after for even k.
# Near the ends of the data the window is either truncated (shift = false: movmean,
# movmedian, gaussian) or shifted to keep its length (shift = true: local regression),
# to [x[1], x[1] + k) at the start and (x[n] - k, x[n]] at the end.
# Both bounds only move forward, so this takes O(n).
# ============================================================================
function window_bounds(x::AbstractVector, k::Real, shift::Bool)
    n = length(x)
    lo = Vector{Int}(undef, n)
    hi = Vector{Int}(undef, n)
    l, h = 1, 0
    for i in 1:n
        a, b = x[i] - k / 2, x[i] + k / 2
        include_a, include_b = true, false
        if shift && a < x[1]
            a, b = x[1], x[1] + k
        elseif shift && b > x[n]
            a, b, include_a, include_b = x[n] - k, x[n], false, true
        end
        while include_a ? x[l] < a : x[l] <= a
            l += 1
        end
        while h < n && (include_b ? x[h+1] <= b : x[h+1] < b)
            h += 1
        end
        lo[i], hi[i] = l, h
    end
    return lo, hi
end

# ============================================================================
# Method: movmean_vector
#
# Mean of the valid values in each window; NaN if the window has none.
# Keeps a running sum while the window slides, so it takes O(n).
# ============================================================================
function movmean_vector(y::AbstractVector, lo, hi)
    result = fill(NaN, length(y))
    s, count = 0.0, 0
    l, h = 1, 0
    for i in eachindex(y)
        while h < hi[i]
            h += 1
            isvalid(y[h]) && (s += y[h]; count += 1)
        end
        while l < lo[i]
            isvalid(y[l]) && (s -= y[l]; count -= 1)
            l += 1
        end
        count > 0 && (result[i] = s / count)
    end
    return result
end

# ============================================================================
# Method: movmedian_vector
#
# Median of the valid values in each window; NaN if the window has none.
# Keeps the window's valid values sorted while it slides.
# ============================================================================
function movmedian_vector(y::AbstractVector, lo, hi)
    result = fill(NaN, length(y))
    window = Float64[]
    l, h = 1, 0
    for i in eachindex(y)
        while h < hi[i]
            h += 1
            isvalid(y[h]) && insert!(window, searchsortedfirst(window, y[h]), y[h])
        end
        while l < lo[i]
            isvalid(y[l]) && deleteat!(window, searchsortedfirst(window, y[l]))
            l += 1
        end
        m = length(window)
        m > 0 && (result[i] = isodd(m) ? window[(m+1)÷2] : (window[m÷2] + window[m÷2+1]) / 2)
    end
    return result
end

# ============================================================================
# Method: gaussian_vector
#
# Weighted mean with Gaussian weights of width σ = k/6 (nearly all weight within
# the window), normalized over the valid values in the window.
# `offsets` (windows counted in points) lets the weights be computed once.
# ============================================================================
function gaussian_vector(y::AbstractVector, x, lo, hi, k, offsets)
    σ = k / 6
    kernel = isnothing(offsets) ? nothing : exp.(-0.5 .* (offsets ./ σ) .^ 2)
    result = fill(NaN, length(y))
    for i in eachindex(y)
        s, wsum = 0.0, 0.0
        for j in lo[i]:hi[i]
            isvalid(y[j]) || continue
            w = isnothing(kernel) ? exp(-0.5 * ((x[j] - x[i]) / σ)^2) : kernel[j-i-first(offsets)+1]
            s += w * y[j]
            wsum += w
        end
        wsum > 0 && (result[i] = s / wsum)
    end
    return result
end

# ============================================================================
# Method: localfit_vector
#
# Least-squares polynomial fit to the valid values in each window, evaluated at
# the window's own point. This covers:
#   - :sgolay  equal weights (on evenly spaced data, the Savitzky–Golay filter)
#   - :lowess / :loess  tricube weights on the distance
#   - :rlowess / :rloess  robust versions (Cleveland's robust LOWESS): after a first
#     smoothing pass, every point gets a weight from its residual (Tukey's bisquare,
#     zero beyond 6 median absolute residuals), and the data are smoothed again with
#     those weights, `iterations` times.
# As in MATLAB, the tricube weight reaches zero at the farthest valid point in the window.
# If a window holds too few points for the requested degree, the degree is lowered.
# ============================================================================
function localfit_vector(y::AbstractVector, x, lo, hi, degree::Int;
    tricube::Bool, robust::Bool, iterations::Int=2, offsets=nothing)

    result = localfit_pass(y, x, lo, hi, degree, tricube, offsets, nothing)
    robust || return result
    valid = findall(isvalid, y)
    ymax = maximum(abs, view(y, valid); init=0.0)
    δ = zeros(length(y))  # robustness weights; zero for NaN and missing
    for _ in 1:iterations
        res = Float64[abs(y[j] - result[j]) for j in valid]
        # At least rounding level: if most points fit exactly, every clearly deviating point gets weight 0.
        s = max(6 * median!(copy(res)), 1e-12 * ymax)
        δ[valid] .= [e >= s ? 0.0 : (1 - (e / s)^2)^2 for e in res]
        result = localfit_pass(y, x, lo, hi, degree, tricube, nothing, δ)
    end
    return result
end

# One smoothing pass: a weighted polynomial fit in every window, with optional
# robustness weights δ per point.
# Speed: with windows counted in points (`offsets`), a full, centred window without
# NaN always gives the same weighted sum of its values, so those weights are computed
# once and the fit becomes a convolution. Other windows solve small normal equations
# in preallocated buffers.
function localfit_pass(y, x, lo, hi, degree, tricube, offsets, δ)
    weight(u) = tricube ? (1 - abs(u)^3)^3 : 1.0
    coefs = isnothing(offsets) ? nothing : fixed_coefs(offsets ./ max(1, maximum(abs, offsets)), weight, degree)

    result = fill(NaN, length(y))
    m = maximum(hi .- lo; init=0) + 1
    yw, u, w = zeros(m), zeros(m), zeros(m)
    A = zeros(degree + 1, degree + 1)
    b = zeros(degree + 1)
    mom = zeros(2degree + 1)

    for i in eachindex(y)
        if !isnothing(coefs) && lo[i] == i + first(offsets) && hi[i] == i + last(offsets)  # full, centred window
            s = 0.0
            for t in eachindex(coefs)
                s += coefs[t] * y[lo[i]+t-1]
            end
            isvalid(s) && (result[i] = s; continue)  # a NaN or missing in the window falls through
        end

        # Collect the valid points; u scaled to [-1, 1] by the farthest one.
        count, dmax = 0, 0.0
        for j in lo[i]:hi[i]
            isvalid(y[j]) || continue
            count += 1
            yw[count], u[count] = y[j], x[j] - x[i]
            w[count] = isnothing(δ) ? 1.0 : δ[j]
            dmax = max(dmax, abs(u[count]))
        end
        count == 0 && continue
        weighted = 0  # points with positive weight (sample points are unique)
        for t in 1:count
            u[t] = dmax > 0 ? u[t] / dmax : 0.0
            w[t] *= weight(u[t])
            weighted += w[t] > 0
        end
        if weighted == 0  # no valid point carries weight (e.g. only the window's edge): weight them equally
            w[1:count] .= 1.0
            weighted = count
        end

        deg = min(degree, weighted - 1)
        while !polyfit!(A, b, mom, u, w, yw, count, deg)
            deg -= 1  # singular: too few points with weight for this degree
        end
        result[i] = b[1]
    end
    return result
end

# Weighted least-squares fit of a polynomial of degree `deg` to the first `count`
# points (u, yw) with weights w, via the normal equations in the buffers A, b and mom.
# Leaves the coefficients in b[1:deg+1]; returns false if the system is singular.
function polyfit!(A, b, mom, u, w, yw, count, deg)
    deg < 0 && return false
    p = deg + 1
    fill!(mom, 0.0)  # mom[k+1] = Σ w·u^k, for k up to 2deg
    fill!(b, 0.0)    # b[a] = Σ w·u^(a-1)·y
    for t in 1:count
        wk = w[t]
        for k in 1:2p-1
            k <= p && (b[k] += wk * yw[t])
            mom[k] += wk
            wk *= u[t]
        end
    end
    for a in 1:p, c in a:p
        A[a, c] = mom[a+c-1]
    end
    F = cholesky!(Symmetric(view(A, 1:p, 1:p), :U); check=false)
    issuccess(F) || return false
    ldiv!(F, view(b, 1:p))
    return true
end

# Weights c such that the fit at the centre of a full window is sum(c .* y).
function fixed_coefs(u, weight, degree)
    w = weight.(u)
    deg = min(degree, count(>(0), w) - 1)
    V = u .^ (0:deg)'
    return w .* (V * ((V' * (w .* V)) \ [1.0; zeros(deg)]))
end

const METHODS = (:movmean, :movmedian, :gaussian, :sgolay, :lowess, :loess, :rlowess, :rloess)

function _smoothdata(A::AbstractArray; method::Symbol, winsize::Union{Nothing,Real},
    dim::Int, samplepoints::Union{Nothing,AbstractVector}, smoothingfactor::Float64, sg_degree::Int)

    method in METHODS || throw(ArgumentError("Unsupported method: $method"))
    dim < 1 && throw(ArgumentError("Dimension must be ≥ 1, got $dim"))
    dim > ndims(A) && throw(ArgumentError("Array has only $(ndims(A)) dimensions"))
    !isnothing(winsize) && winsize <= 0 && throw(ArgumentError("Window size must be positive, got $winsize"))
    length(A) <= 1 && return A

    n = size(A, dim)
    by_points = isnothing(samplepoints)
    x = by_points ? (1:n) : samplepoints
    length(x) == n || throw(ArgumentError("samplepoints has $(length(x)) values, but the data has $n along dimension $dim"))
    all(>(0), diff(x)) || throw(ArgumentError("samplepoints must be sorted and unique"))

    k = if !isnothing(winsize)
        winsize
    elseif by_points
        default_winsize(n, smoothingfactor)
    else
        smoothingfactor * (last(x) - first(x))
    end
    by_points && !isinteger(k) && throw(ArgumentError("Without samplepoints the window counts points, so it must be an integer, got $k"))
    lo, hi = window_bounds(x, k, method in (:sgolay, :lowess, :loess, :rlowess, :rloess))
    # As documented for MATLAB: less than the window size, or with sample points the most points in any window.
    maxpoints = by_points ? k : maximum(hi .- lo) + 1
    if method == :sgolay && sg_degree >= maxpoints
        throw(ArgumentError("sg_degree ($sg_degree) must be less than the window size ($maxpoints points)"))
    end
    # Positions of a full window relative to its centre, when the window counts points.
    offsets = by_points ? (-(Int(k) ÷ 2):(Int(k) - 1 - Int(k) ÷ 2)) : nothing

    function proc_fun(vec::AbstractVector)
        if method == :movmean
            movmean_vector(vec, lo, hi)
        elseif method == :movmedian
            movmedian_vector(vec, lo, hi)
        elseif method == :gaussian
            gaussian_vector(vec, x, lo, hi, k, offsets)
        elseif method == :sgolay
            localfit_vector(vec, x, lo, hi, sg_degree; tricube=false, robust=false, offsets)
        else
            degree = method in (:loess, :rloess) ? 2 : 1
            localfit_vector(vec, x, lo, hi, degree; tricube=true, robust=method in (:rlowess, :rloess), offsets)
        end
    end

    return mapslices(proc_fun, A; dims=dim)
end

function _smoothdata(A::Base.SkipMissing; method::Symbol, winsize::Union{Nothing,Real},
    dim::Int, samplepoints::Union{Nothing,AbstractVector}, smoothingfactor::Float64, sg_degree::Int)

    samplepoints = isnothing(samplepoints) ? nothing : samplepoints[collect(keys(A))]
    A = collect(A)
    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

"""
    smoothdata(A, [method], [winsize]; dim=1, samplepoints=nothing, smoothingfactor=0.25, sg_degree=2)

Smooth noisy data in the array `A` along dimension `dim`, like MATLAB's `smoothdata`.

# Arguments
- `A::AbstractArray`: Input data array.
- `method::Symbol`: Smoothing method; options are:
  - `:movmean` (default): Moving average.
  - `:movmedian`: Moving median.
  - `:gaussian`: Gaussian-weighted average (standard deviation `winsize/6`).
  - `:(r)lowess`: (Robust) local regression with a linear fit, tricube weights.
  - `:(r)loess`: (Robust) local regression with a quadratic fit, tricube weights.
  - `:sgolay`: Savitzky–Golay filter (local polynomial fit of degree `sg_degree`).
  The robust methods smooth twice more after a first pass, giving each point a weight
  from its residual, so outliers are ignored.
- `winsize`: Window size. Counts points, or is in the units of `samplepoints` if those
  are given. If `nothing`, it is `smoothingfactor` times the data length (or span of
  `samplepoints`).

# Keyword Arguments
- `dim::Int=1`: Dimension along which to smooth.
- `samplepoints`: Sorted, unique positions of the data along `dim`, for unevenly spaced data.
- `smoothingfactor::Float64=0.25`: Factor for the default window size.
- `sg_degree::Int=2`: Polynomial degree for the Savitzky–Golay filter. Must be less than
  `winsize` (with `samplepoints`: less than the most points in any window).

# Behaviour
As documented for MATLAB's `smoothdata`:
- The window around a point at `x` covers `x - winsize/2` (included) to `x + winsize/2`
  (excluded). Without `samplepoints`, `x` is the index, so a window of `k` points is
  centred for odd `k` and holds `k/2` points before and `k/2 - 1` after for even `k`.
  With `samplepoints`, the window never reaches across a gap wider than `winsize`.
- Near the ends of the data, `:movmean`, `:movmedian` and `:gaussian` truncate the window;
  the local regression methods shift it to keep its full size.
- `NaN` and `missing` values are skipped. A point whose window holds only `NaN` or
  `missing` gives `NaN`; every other point, including a `NaN` one, gets a smoothed value.
  If a window holds too few valid points for the polynomial degree, the degree is lowered.

# Returns
A new array of the same size as `A`, with the smoothing method applied along dimension `dim`.
"""
function smoothdata(A::Union{Base.SkipMissing,AbstractArray};
    method::Symbol=:movmean, winsize=nothing, dim::Int=1, samplepoints=nothing,
    smoothingfactor::Float64=0.25, sg_degree::Int=2)

    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

function smoothdata(A::Union{Base.SkipMissing,AbstractArray}, winsize::Real;
    method::Symbol=:movmean, dim::Int=1, samplepoints=nothing,
    smoothingfactor::Float64=0.25, sg_degree::Int=2)

    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

function smoothdata(A::Union{Base.SkipMissing,AbstractArray}, method::Symbol;
    winsize=nothing, dim::Int=1, samplepoints=nothing,
    smoothingfactor::Float64=0.25, sg_degree::Int=2)

    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

function smoothdata(A::Union{Base.SkipMissing,AbstractArray}, method::Symbol, winsize::Real;
    dim::Int=1, samplepoints=nothing,
    smoothingfactor::Float64=0.25, sg_degree::Int=2)

    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

end  # module SmoothData
