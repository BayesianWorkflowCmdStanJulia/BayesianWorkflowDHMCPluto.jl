### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 5aba0e64-4f1f-445b-93c5-66e9771b8479
using Pkg

# ╔═╡ fd219680-6432-452a-9f9c-bd5211e722cb
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowDHMCPluto"))

# ╔═╡ 59900cbe-569a-4c97-bcb8-52570fffc24e
begin
	# Graphics related packages
	using CairoMakie

	# Support functions, Bayesian Workflow data and DynamicHMC.jl
	using BayesianWorkflowDHMCPlutoSupport
end

# ╔═╡ f8dc2386-952f-421d-8df7-ff1bf914fee2
md" ## Chapter 6.3 - Using simulations: a simulation experiment to understand measurement error."

# ╔═╡ 37e886ec-8302-4163-b67c-364455d59230
md" ##### Set page layout for notebook."

# ╔═╡ 19a759af-8682-42ad-ad4c-96dcb1975bb9
notebook_layout()

# ╔═╡ 0185326c-82f5-409e-9dde-fa929f1f35b6
md"""
Section 6.3 of the book, following `misc/chapter_06/section_06_03`: measurement error in ``x`` attenuates a regression slope, measurement error in ``y`` does not (Figure 6.3), and exercise 6.10(e), the attenuation as a function of the measurement error. As in the book, the regressions are least-squares fits (the book uses `lm`); there are no Stan models, so this notebook is the CmdStan notebook with the DynamicHMC support package.
"""

# ╔═╡ 84b81c3a-3922-411d-b41c-6a352dd6319a
begin
	rng = Xoshiro(123)
	n = 1000
	x = 10 .* rand(rng, n)
	a, b, sigma = 0.2, 0.3, 0.5
	y = a .+ b .* x .+ sigma .* randn(rng, n)
	sigma_y, sigma_x = 1.0, 4.0
	y_star = y .+ sigma_y .* randn(rng, n)
	x_star = x .+ sigma_x .* randn(rng, n)
end;

# ╔═╡ 965f21a4-171c-4542-86e4-5e865ded8235
function ols(x, y)
	X = [ones(length(x)) x]
	β = X \ y
	resid = y .- X * β
	s = sqrt(sum(abs2, resid) / (length(y) - 2))
	se = s .* sqrt.(diag(inv(X' * X)))
	(a = β[1], b = β[2], se_a = se[1], se_b = se[2], sigma = s)
end;

# ╔═╡ 85348153-1210-4a30-85e1-508801805644
fits = DataFrame([merge((data = name,), ols(xx, yy)) for (name, xx, yy) in [
	("x, y (no measurement error)", x, y), ("x, y* (error in y)", x, y_star),
	("x*, y (error in x)", x_star, y), ("x*, y* (error in both)", x_star, y_star)]])

# ╔═╡ cb56b549-25c6-4c51-bbda-396139cafaa7
md" #### Figure 6.3: fitted regression lines with and without measurement error."

# ╔═╡ 1a29909d-ed1c-438f-aa91-c9128da65546
let
	f = Figure(; size = (900, 800))
	panels = [(x, y, "No measurement error"), (x, y_star, "Measurement error on y"),
		(x_star, y, "Measurement error on x"), (x_star, y_star, "Measurement error on x and y")]
	for (i, (xx, yy, title)) in enumerate(panels)
		row, col = fldmod1(i, 2)
		ax = Axis(f[row, col]; title, xlabel = col == 1 || true ? (row == 2 ? "x*" : "x") : "", ylabel = col == 1 ? "y" : "y*")
		scatter!(ax, xx, yy; color = (:black, 0.4), markersize = 2)
		fit = ols(xx, yy)
		lines!(ax, [-15, 25], fit.a .+ fit.b .* [-15, 25]; color = :red, linewidth = 2)
		text!(ax, -14, 7; text = "slope $(round(fit.b; digits = 2))", color = :red)
		limits!(ax, -15, 25, -4, 8)
	end
	f
end

# ╔═╡ b44b5618-68e3-4464-94d8-6f9a4f67009b
md"
The slope stays at 0.3 with error in ``y``, but is attenuated to about 0.1 with error in ``x``. The theoretical attenuation factor is ``\text{var}(x) / (\text{var}(x) + \sigma_x^2)``, with ``\text{var}(x) = 100/12`` for ``x`` uniform on (0, 10):
"

# ╔═╡ 9f2abe9e-937c-4470-99c9-c4b73029a949
(theoretical_slope = b * (100 / 12) / (100 / 12 + sigma_x^2), estimated = ols(x_star, y).b)

# ╔═╡ 3bf471c7-de93-431e-bba9-ff895d2b53ec
md" #### Exercise 6.10(e): attenuation as a function of the measurement error."

# ╔═╡ 4c175f7c-0693-4892-a7a5-c51eb8f76e1d
let
	rng = Xoshiro(7)
	sx = 0:0.25:6
	f = Figure(; size = (900, 380))
	ax = Axis(f[1, 1]; xlabel = "sd of measurement error in x", ylabel = "estimated slope")
	est = [ols(x .+ s .* randn(rng, n), y).b for s in sx]
	scatter!(ax, sx, est; color = :black)
	lines!(ax, sx, b .* (100 / 12) ./ (100 / 12 .+ sx .^ 2); color = :red, label = "theory")
	axislegend(ax)
	ax = Axis(f[1, 2]; xlabel = "sd of measurement error in y", ylabel = "estimated slope")
	sy = 0:0.25:6
	scatter!(ax, sy, [ols(x, y .+ s .* randn(rng, n)).b for s in sy]; color = :black)
	hlines!(ax, [b]; color = :red)
	f
end

# ╔═╡ c8ffcfa9-6458-4871-a366-27e63f7ccf07
md"
Error in ``y`` leaves the slope unbiased but makes it noisier; error in ``x`` biases it toward zero.
"

# ╔═╡ Cell order:
# ╠═5aba0e64-4f1f-445b-93c5-66e9771b8479
# ╠═fd219680-6432-452a-9f9c-bd5211e722cb
# ╠═59900cbe-569a-4c97-bcb8-52570fffc24e
# ╟─f8dc2386-952f-421d-8df7-ff1bf914fee2
# ╟─37e886ec-8302-4163-b67c-364455d59230
# ╠═19a759af-8682-42ad-ad4c-96dcb1975bb9
# ╟─0185326c-82f5-409e-9dde-fa929f1f35b6
# ╠═84b81c3a-3922-411d-b41c-6a352dd6319a
# ╠═965f21a4-171c-4542-86e4-5e865ded8235
# ╠═85348153-1210-4a30-85e1-508801805644
# ╟─cb56b549-25c6-4c51-bbda-396139cafaa7
# ╠═1a29909d-ed1c-438f-aa91-c9128da65546
# ╟─b44b5618-68e3-4464-94d8-6f9a4f67009b
# ╠═9f2abe9e-937c-4470-99c9-c4b73029a949
# ╟─3bf471c7-de93-431e-bba9-ff895d2b53ec
# ╠═4c175f7c-0693-4892-a7a5-c51eb8f76e1d
# ╟─c8ffcfa9-6458-4871-a366-27e63f7ccf07
