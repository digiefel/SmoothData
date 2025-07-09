using GLMakie
using BenchmarkTools
using Random
using Revise
using SmoothData

# %%
# Generate test data with noise and NaNs
Random.seed!(123)
x = range(0, 10π, 1000)
# y = sin.(x) .+ 0.5randn(1000)  # Original data
y = [1:5:20;]' .+ sin.(x) + 0.5randn(1000, 4)  # Original data
# y = convert(Array{Union{Missing,Float64}}, y)
# y[rand(1:1000, 10), 3] .= missing  # Add some missing

# Create a figure for visualization
fig = Figure(; size=(1600, 800))
ax = [Axis(fig[row, col]) for row in 1:4, col in 1:2]
methods = [:movmean, :movmedian, :gaussian, :sgolay, :lowess, :loess, :rlowess, :rloess]
titles = ["Moving Mean", "Moving Median", "Gaussian", "Savitzky-Golay", "LOWESS", "LOESS", "Robust LOWESS", "Robust LOESS"]

# Common parameters
winsize = 21
sg_degree = 3

# %%
# Apply all methods and plot
# x2 = x[collect(keys(skipmissing(y)))]
x2 = x
for (i, method) in enumerate(methods)
    # Smooth the data
    smoothed = smoothdata(y, method, winsize; sg_degree, samplepoints=x)

    # Plot the 2D data
    for j in axes(y, 2)
        scatter!(ax[i], x2, y[:, j], color=(:gray, 0.3), markersize=5, label="Original")
        lines!(ax[i], x2, smoothed[:, j], linewidth=2, label=titles[i])
    end
    ax[i].title = titles[i]
    ax[i].xgridvisible = false
    ax[i].ygridvisible = false
end

fig[0, :] = Legend(fig, ax[1], "Smoothing Methods", framevisible=false, merge=true)
display(fig)

# %% Edge case tests
tiny_data = [1.0, 2.0, 3.0]
println("Tiny data: ", smoothdata(tiny_data, :movmean, 3))

println("\nEdge case tests:")
tiny_data = [NaN, 2.0, 3.0]
println("Tiny data with NaNs: ", smoothdata(tiny_data, :movmean, 3))

# %% Benchmarking tests
println("\nBenchmarking different methods:")
data_2d = randn(1000, 10)  # Add a second dimension for testing
data_2d[rand(1:1000, 50), :] .= NaN

# Warmup
smoothdata(y, :movmean, winsize)

# 1D benchmarks
println("\n1D Benchmarks (length=1000):")
for method in methods
    println("$method:")
    b = @benchmark smoothdata($y, $method, $winsize; sg_degree=$sg_degree, samplepoints=$x)
    display(b)
end

# %% 2D benchmarks
println("\n2D Benchmarks (1000×10 matrix along dim=1):")
for method in methods
    println("$method:")
    b = @benchmark smoothdata($data_2d, $method, $winsize; dim=1, sg_degree=$sg_degree)
    display(b)
end

# 2D massive data benchmarks
println("\n2D Benchmarks (10000×1000 matrix along dim=1):")
data_2d_large = randn(10000, 1000)  # Add a second dimension for testing

for method in methods
    println("$method:")
    b = @benchmark smoothdata($data_2d_large, $method, $winsize; dim=1, sg_degree=$sg_degree) samples=10
    display(b)
end