module SmoothData

export smoothdata

using SavitzkyGolay
using LinearAlgebra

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

# Helper function to compute median
function median(x::AbstractVector{Float64})
    n = length(x)
    if n == 0
        return NaN
    end

    # Make a copy to avoid modifying the input
    x_sorted = sort(x)

    if n % 2 == 0
        return (x_sorted[n÷2] + x_sorted[n÷2+1]) / 2
    else
        return x_sorted[(n+1)÷2]
    end
end

function median!(x::AbstractVector{Float64})
    n = length(x)
    if n == 0
        return NaN
    end

    # sort the vector in place
    sort!(x)

    if n % 2 == 0
        return (x[n÷2] + x[n÷2+1]) / 2
    else
        return x[(n+1)÷2]
    end
end

# ============================================================================
# Method: movmean_vector
#
# Essentially, the same as this:
# function movmean_vector(vec::AbstractVector, winsize::Int)
#     n = length(vec)
#     half = winsize ÷ 2
#     even_win = (winsize - 1) % 2
#     result = similar(vec)
#     for i in axes(vec, 1)
#         lo = max(1, i - half + even_win)
#         hi = min(n, i + half)
#         result[i] = mean(view(vec, lo:hi))
#     end
#     return result
# end
# 
# Handles missing values and NaNs, and is almost 50x faster than the above.
# Allocates only O(n) memory.
# ===========================================================================
function movmean_vector(vec::AbstractVector{<:Union{Real,Missing}}, winsize::Int)
    @inline isvalid(x) = !ismissing(x) && !isnan(x)

    n = length(vec)
    half = winsize ÷ 2
    result = fill(NaN, n)
    n == 0 && return result
    odd_win = winsize % 2

    current_sum = 0.0
    invalid_count = 0
    left = 1
    right = 0

    # =====================================
    # Phase 1: Left expansion (1 to half)
    # =====================================
    phase1_end = min(odd_win + half, n)
    for i in 1:phase1_end
        # Expand window to i + half (capped at n)
        new_right = min(i + half, n)
        while right < new_right
            right += 1
            x = vec[right]
            isvalid(x) ? (current_sum += x) : (invalid_count += 1)
        end
        result[i] = invalid_count == 0 ? current_sum / (right - left + 1) : NaN
    end

    # =====================================
    # Phase 2: Central sliding (full window)
    # =====================================
    phase2_start = phase1_end + 1
    phase2_end = n > half ? n - half : 0
    for i in phase2_start:phase2_end
        # Remove outgoing left
        x = vec[left]
        isvalid(x) ? (current_sum -= x) : (invalid_count -= 1)
        left += 1

        # Add incoming right
        right += 1
        x = vec[right]
        isvalid(x) ? (current_sum += x) : (invalid_count += 1)

        result[i] = invalid_count == 0 ? current_sum / winsize : NaN
    end

    # =====================================
    # Phase 3: Right contraction
    # =====================================
    for i in (phase2_end+1):n
        # Remove outgoing left
        x = vec[left]
        isvalid(x) ? (current_sum -= x) : (invalid_count -= 1)
        left += 1

        # Calculate remaining window size
        window_size = right - left + 1
        result[i] = invalid_count == 0 ? current_sum / window_size : NaN
    end

    return result
end


# ============================================================================
# Method: movmedian_vector
#
# Applies a moving median to a 1D vector using a centered window.
# Equivalent to:
# 
# function movmedian_vector(vec::AbstractVector, winsize::Int)
#     n = length(vec)
#     half = (winsize - 1) ÷ 2
#     result = similar(vec)
#     for i in 1:n
#         lo = max(1, i - half)
#         hi = min(n, i + half)
#         result[i] = median(view(vec, lo:hi))
#     end
#     return result
# end
#
# Handles missing values and NaNs, and is 10x faster than the naive implementation.
# Allocates only O(n) memory, compared to O(n^2) for the naive version.
# ============================================================================
function movmedian_vector(vec::AbstractVector{<:Union{Real,Missing}}, winsize::Int)
    # Helper functions
    @inline isvalid(x) = !ismissing(x) && !(x isa AbstractFloat && isnan(x))

    function insert_sorted!(arr::Vector{Float64}, x::Float64)
        idx = searchsortedfirst(arr, x)
        insert!(arr, idx, x)
    end

    function delete_sorted!(arr::Vector{Float64}, x::Float64)
        idx = searchsortedfirst(arr, x)
        if idx <= length(arr) && arr[idx] == x
            deleteat!(arr, idx)
        end
    end

    # Main function
    n = length(vec)
    half = (winsize - 1) ÷ 2
    result = fill(NaN, n)
    n == 0 && return result

    # Data storage and state tracking
    window = Float64[]      # Stores valid elements in current window
    invalid_count = 0       # Tracks invalid elements in window
    left = 1                # Left boundary (1-based)
    right = 0               # Right boundary (1-based)

    # Precompute boundaries for all positions
    lo = [max(1, i - half) for i in 1:n]
    hi = [min(n, i + half) for i in 1:n]

    # ================================================
    # Single unified processing loop
    # ================================================
    for i in 1:n
        # Expand window to current right boundary
        while right < hi[i]
            right += 1
            x = vec[right]
            if isvalid(x)
                insert_sorted!(window, Float64(x))
            else
                invalid_count += 1
            end
        end

        # Contract window from left
        while left < lo[i]
            x = vec[left]
            if isvalid(x)
                delete_sorted!(window, Float64(x))
            else
                invalid_count -= 1
            end
            left += 1
        end

        # Compute result
        if invalid_count == 0
            result[i] = median!(window)
        else
            result[i] = NaN
        end
    end

    return result
end


# ============================================================================
# Method: gaussian_vector
#
# Applies Gaussian smoothing to a 1D vector using a Gaussian kernel of length
# winsize. Boundary conditions are handled by mirroring.
# ============================================================================
function gaussian_vector(vec::AbstractVector, winsize::Int)
    n = length(vec)
    half = (winsize - 1) ÷ 2
    σ = winsize / 6  # Approximation: nearly all data falls within ±3σ
    x = collect(-half:half)
    kernel = exp.(-0.5 .* (x ./ σ) .^ 2)
    kernel /= sum(kernel)
    result = similar(vec)
    for i in 1:n
        acc = 0.0
        for (k, shift) in enumerate(x)
            j = i + shift
            # Mirror boundaries: if out-of-bounds, reflect index.
            j = j < 1 ? 1 - j : (j > n ? 2 * n - j : j)
            acc += kernel[k] * vec[j]
        end
        result[i] = acc
    end
    return result
end

# ============================================================================
# Method: local_regression_vector
#
# Applies local regression smoothing (lowess or loess) on a 1D vector using a
# sliding window. Uses tricube weighting and a polynomial fit of degree polydeg.
# ============================================================================
# function local_regression_vector(vec::AbstractVector, winsize::Int, polydeg::Int; samplepoints=nothing)
#     n = length(vec)
#     half = (winsize - 1) ÷ 2
#     result = similar(vec)
#     sp = isnothing(samplepoints) ? collect(1:n) : samplepoints
#     anymissing = any(ismissing, vec)

#     for i in 1:n
#         lo = max(1, i - half)
#         hi = min(n, i + half)
#         xwin = view(sp, lo:hi)
#         # any(ismissing, xwin) && result[i] = missing && continue
#         ywin = view(vec, lo:hi)
#         if anymissing && any(ismissing, ywin)
#             result[i] = missing
#             continue
#         end

#         # Center x values for numerical stability
#         x0 = sp[i]
#         x_centered = xwin .- x0

#         # Build Vandermonde matrix
#         X = hcat([x_centered .^ j for j in 0:polydeg]...)

#         # Compute tricube weights
#         d = abs.(x_centered)
#         maxd = maximum(d)
#         w = maxd == 0 ? ones(length(d)) : (1 .- (d ./ maxd) .^ 3) .^ 3

#         # Solve weighted least squares
#         W = Diagonal(w)
#         beta = (X' * W * X) \ (X' * W * ywin)
#         result[i] = beta[1]
#     end
#     return result
# end

function local_regression_vector(vec::AbstractVector{<:Union{Float64,Missing}}, winsize::Int, polydeg::Int;
    samplepoints=nothing, robust::Bool=false, iterations::Int=3)
    n = length(vec)
    half = (winsize - 1) ÷ 2
    result = similar(vec)
    sp = isnothing(samplepoints) ? (1:n) : samplepoints

    # Choose between robust and non-robust implementations
    if robust
        _robust_loess!(result, vec, sp, n, half, winsize, polydeg, iterations)
    else
        _standard_loess!(result, vec, sp, n, half, winsize, polydeg)
    end

    return result
end

# Standard LOESS implementation without robust fitting
function _standard_loess!(result, vec, sp, n, half, winsize, polydeg)
    # Pre-allocate only what's needed for standard LOESS
    x_matrix = Matrix{Float64}(undef, winsize, polydeg + 1)
    w_diag = Vector{Float64}(undef, winsize)
    y_buffer = Vector{Float64}(undef, winsize)
    XWX = Matrix{Float64}(undef, polydeg + 1, polydeg + 1)
    XWy = Vector{Float64}(undef, polydeg + 1)
    beta = Vector{Float64}(undef, polydeg + 1)

    for i in 1:n
        # Define window boundaries
        lo = max(1, i - half)
        hi = min(n, i + half)

        # Skip points with missing values in their window
        if any(ismissing, view(vec, lo:hi))
            continue
        end

        x0 = sp[i]
        window_size = hi - lo + 1

        # Fill data and design matrix
        for (idx, j) in enumerate(lo:hi)
            x_val = sp[j] - x0
            y_buffer[idx] = vec[j]

            # Build Vandermonde matrix efficiently
            x_matrix[idx, 1] = 1.0
            for p in 1:polydeg
                x_matrix[idx, p+1] = x_matrix[idx, p] * x_val
            end
        end

        # Compute distance weights (tricube function)
        if polydeg >= 1
            distances = view(x_matrix, 1:window_size, 2)
            max_dist = maximum(abs, distances)

            if max_dist > 0
                for j in 1:window_size
                    u = abs(distances[j]) / max_dist
                    w_diag[j] = (1.0 - u^3)^3
                end
            else
                fill!(view(w_diag, 1:window_size), 1.0)
            end
        else
            fill!(view(w_diag, 1:window_size), 1.0)
        end

        # Calculate weighted least squares components
        fill!(XWX, 0.0)
        fill!(XWy, 0.0)

        for j in 1:window_size
            wt = w_diag[j]
            y = y_buffer[j]

            for k in 1:(polydeg+1)
                x_wt = x_matrix[j, k] * wt
                XWy[k] += x_wt * y

                # Only compute lower triangle
                for l in 1:k
                    XWX[k, l] += x_wt * x_matrix[j, l]
                end
            end
        end

        # Mirror the upper triangle
        for k in 1:polydeg+1, l in (k+1):(polydeg+1)
            XWX[k, l] = XWX[l, k]
        end

        # Solve the system
        ldiv!(beta, cholesky!(Symmetric(XWX)), XWy)
        result[i] = beta[1]
    end
end

# Robust LOESS implementation with iterative reweighting
function _robust_loess!(result, vec, sp, n, half, winsize, polydeg, iterations)
    # Pre-allocate all buffers needed for robust fitting
    x_matrix = Matrix{Float64}(undef, winsize, polydeg + 1)
    w_diag = Vector{Float64}(undef, winsize)
    robust_weights = ones(Float64, winsize)
    y_buffer = Vector{Float64}(undef, winsize)
    residuals = Vector{Float64}(undef, winsize)
    XWX = Matrix{Float64}(undef, polydeg + 1, polydeg + 1)
    XWy = Vector{Float64}(undef, polydeg + 1)
    beta = Vector{Float64}(undef, polydeg + 1)

    # Buffer for median calculation
    sorted_residuals = Vector{Float64}(undef, winsize)

    for i in 1:n
        # Define window boundaries
        lo = max(1, i - half)
        hi = min(n, i + half)

        # Skip points with missing values in their window
        if any(ismissing, view(vec, lo:hi))
            continue
        end

        x0 = sp[i]
        window_size = hi - lo + 1

        # Fill data and design matrix
        for (idx, j) in enumerate(lo:hi)
            x_val = sp[j] - x0
            y_buffer[idx] = vec[j]

            # Build Vandermonde matrix efficiently
            x_matrix[idx, 1] = 1.0
            for p in 1:polydeg
                x_matrix[idx, p+1] = x_matrix[idx, p] * x_val
            end
        end

        # Compute distance weights (tricube function)
        if polydeg >= 1
            distances = view(x_matrix, 1:window_size, 2)
            max_dist = maximum(abs, distances)

            if max_dist > 0
                for j in 1:window_size
                    u = abs(distances[j]) / max_dist
                    w_diag[j] = (1.0 - u^3)^3
                end
            else
                fill!(view(w_diag, 1:window_size), 1.0)
            end
        else
            fill!(view(w_diag, 1:window_size), 1.0)
        end

        # Reset robust weights for new point
        fill!(view(robust_weights, 1:window_size), 1.0)

        # Robust regression loop
        for iter in 1:iterations
            # Calculate weighted least squares components
            fill!(XWX, 0.0)
            fill!(XWy, 0.0)

            for j in 1:window_size
                # Combine distance weights with robust weights
                wt = w_diag[j] * robust_weights[j]
                y = y_buffer[j]

                for k in 1:(polydeg+1)
                    x_wt = x_matrix[j, k] * wt
                    XWy[k] += x_wt * y

                    # Only compute lower triangle
                    for l in 1:k
                        XWX[k, l] += x_wt * x_matrix[j, l]
                    end
                end
            end

            # Mirror the upper triangle
            for k in 1:polydeg+1, l in (k+1):(polydeg+1)
                XWX[k, l] = XWX[l, k]
            end

            # Solve the system
            ldiv!(beta, cholesky!(Symmetric(XWX)), XWy)

            # For final iteration, just use the constant term
            if iter == iterations
                result[i] = beta[1]
                break
            end

            # Calculate residuals for robust weighting
            for j in 1:window_size
                # Compute fitted value
                fit_val = 0.0
                for k in 1:(polydeg+1)
                    fit_val += beta[k] * x_matrix[j, k]
                end
                residuals[j] = abs(y_buffer[j] - fit_val)
            end

            # Use bisquare weighting for robustness (Tukey's biweight)
            # Calculate in-place median of absolute residuals
            copyto!(sorted_residuals, 1, residuals, 1, window_size)
            s = 6.0 * median!(view(sorted_residuals, 1:window_size))

            if s > 0
                for j in 1:window_size
                    r = residuals[j] / s
                    robust_weights[j] = r >= 1.0 ? 0.0 : (1.0 - r^2)^2
                end
            end
        end
    end
end

# ============================================================================
# Method: sgolay_vector
#
# Applies Savitzky–Golay smoothing to a 1D vector using SavitzkyGolay.jl
# ============================================================================
# function sgolay_vector(vec::AbstractVector, winsize::Int, sg_degree::Int)
#     return savitzky_golay(vec, winsize, sg_degree).y
# end
function sgolay_vector(vec::AbstractVector, winsize::Int, sg_degree::Int)
    n = length(vec)
    half = (winsize - 1) ÷ 2
    result = similar(vec)

    # Create numeric version with NaN replacement
    vec_numeric = map(x -> coalesce(x, NaN), vec)
    smoothed = savitzky_golay(vec_numeric, winsize, sg_degree).y

    # Apply missing mask
    for i in 1:n
        lo = max(1, i - half)
        hi = min(n, i + half)
        window = view(vec, lo:hi)
        result[i] = any(ismissing, window) ? missing : smoothed[i]
    end
    return result
end

function _smoothdata(A::AbstractArray; method::Symbol, winsize::Union{Nothing,Int},
    dim::Int, samplepoints::Union{Nothing,AbstractArray}, smoothingfactor::Float64, sg_degree::Int)

    if length(A) <= 1
        return A
    end
    
    dim < 1 && throw(ArgumentError("Dimension must be ≥ 1, got $dim"))
    dim > ndims(A) && throw(ArgumentError("Array has only $(ndims(A)) dimensions"))

    # Determine window size
    len_dim = size(A, dim)
    ws = isnothing(winsize) ? default_winsize(len_dim, smoothingfactor) : winsize

    # For a window of 1, no smoothing is performed: return input as is.
    if ws == 1
        return A
    end

    # Validate winsize for specific methods:
    if method == :sgolay && ws < sg_degree + 2
        throw(ArgumentError("Window size ($ws) too small for Savitzky–Golay filter with polynomial degree $sg_degree (requires ≥ $(sg_degree+2))."))
    elseif method ∈ (:lowess, :rlowess) && ws < 3
        throw(ArgumentError("Window size ($ws) too small for (robust) LOWESS (requires ≥ 3)."))
    elseif method ∈ (:loess, :rloess) && ws < 4
        throw(ArgumentError("Window size ($ws) too small for (robust) LOESS (requires ≥ 4)."))
    end

    # Processing function for 1D slices
    function proc_fun(vec::AbstractVector)
        length(vec) < 2 && return vec

        # If the vector is constant, return it immediately.
        if all(x -> isapprox(x, vec[1]; atol=1e-8), vec)
            return vec
        end

        if method == :movmean
            movmean_vector(vec, ws)
        elseif method == :movmedian
            movmedian_vector(vec, ws)
        elseif method == :gaussian
            gaussian_vector(vec, ws)
        elseif method ∈ (:lowess, :loess, :rlowess, :rloess)
            polydeg = method ∈ (:loess, :rloess) ? 2 : 1
            robust = method ∈ (:rlowess, :rloess)
            local_regression_vector(vec, ws, polydeg; samplepoints, robust)
        elseif method == :sgolay
            sgolay_vector(vec, ws, sg_degree)
        else
            throw(ArgumentError("Unsupported method: $method"))
        end
    end

    return mapslices(proc_fun, A; dims=dim)
end

function _smoothdata(A::Base.SkipMissing; method::Symbol, winsize::Union{Nothing,Int},
    dim::Int, samplepoints::Union{Nothing,AbstractArray}, smoothingfactor::Float64, sg_degree::Int)

    samplepoints = isnothing(samplepoints) ? nothing : samplepoints[collect(keys(A))]
    A = collect(A)
    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

"""
Smoothes noisy data in the array A along the specified dimension using the
chosen method.

# Arguments
- `A::AbstractArray`: Input data array.
- `method::Symbol`: Smoothing method; options are:
  - `:movmean` (default): Moving average.
  - `:movmedian`: Moving median.
  - `:gaussian`: Gaussian filtering.
  - `:(r)lowess`: (Robust) Local regression with linear fit (polynomial degree 1).
  - `:(r)loess`: (Robust) Local regression with quadratic fit (polynomial degree 2).
  - `:sgolay`: Savitzky–Golay filtering.
- `winsize`: Window size (integer). If `nothing`, it is computed as a function of
             the data length along `dim` and `smoothingfactor`.

# Keyword Arguments
- `dim::Int=1`: Dimension along which to smooth.
- `samplepoints`: A vector of sample points for nonuniformly spaced data (default is indices).
- `smoothingfactor::Float64=0.25`: Factor to compute default window size when `winsize` is not provided.
- `sg_degree::Int=2`: Polynomial degree for the Savitzky–Golay filter.

# Returns
A new array of the same size as A, with the smoothing method applied along dimension `dim`.
"""
function smoothdata(A::Union{Base.SkipMissing,AbstractArray};
    method::Symbol=:movmean, winsize=nothing, dim::Int=1, samplepoints=nothing,
    smoothingfactor::Float64=0.25, sg_degree::Int=2)

    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

function smoothdata(A::Union{Base.SkipMissing,AbstractArray}, winsize::Int;
    method::Symbol=:movmean, dim::Int=1, samplepoints=nothing,
    smoothingfactor::Float64=0.25, sg_degree::Int=2)

    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

function smoothdata(A::Union{Base.SkipMissing,AbstractArray}, method::Symbol;
    winsize=nothing, dim::Int=1, samplepoints=nothing,
    smoothingfactor::Float64=0.25, sg_degree::Int=2)

    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

function smoothdata(A::Union{Base.SkipMissing,AbstractArray}, method::Symbol, winsize::Int;
    dim::Int=1, samplepoints=nothing,
    smoothingfactor::Float64=0.25, sg_degree::Int=2)

    _smoothdata(A; method, winsize, dim, samplepoints, smoothingfactor, sg_degree)
end

end  # module SmoothData