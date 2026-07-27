using Plots
plotly() 

n_pontos = 1000 
raio = 1        
voltas = 5       
altura_total = 10 

t = range(0, voltas, length=n_pontos)

theta = t .* 2π

x = raio .* cos.(theta)
y = raio .* sin.(theta)
z = t .* (altura_total / voltas)

distancia = sqrt.(x.^2 .+ y.^2 .+ z.^2)

scatter(x, y, z, 
    marker_z = distancia,           
    color = cgrad([:black, :green]), 
    markersize = 2, 
    markerstrokewidth = 0,           
    xlims = (-2, 2), 
    ylims = (-2, 2), 
    zlims = (0, altura_total + 1),
    size = (800, 600),
    legend = false
)