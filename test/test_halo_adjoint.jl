using Enzyme

fill_halos!(fields) = (fill_halo_regions!(fields); nothing)

parent_data(fields::Tuple) = map(f -> Array(parent(f)), fields)
parent_data(field) = Array(parent(field))

set_parent!(field, data) = copyto!(parent(field), on_architecture(arch, data))
set_parent!(fields::Tuple, data) = foreach(set_parent!, fields, data)

random_parent(fields::Tuple) = map(random_parent, fields)
random_parent(field) = rand(size(parent(field))...)

dot_data(a::Tuple, b::Tuple) = sum(map(dot, a, b))
dot_data(a, b) = dot(a, b)

# The adjoint of halo filling F satisfies (Fᵀ w) ⋅ d = w ⋅ (F d) for any halo-inclusive data d and seed w.
function halo_fill_adjoint_mismatch(fields, shadows)
    w, d = random_parent(fields), random_parent(fields)
    set_parent!(fields, d)
    fill_halos!(fields)
    w_dot_Fd = dot_data(w, parent_data(fields))

    set_parent!(fields, d)
    set_parent!(shadows, w)
    autodiff(Reverse, fill_halos!, Const, Duplicated(fields, shadows))
    Fᵀw_dot_d = dot_data(parent_data(shadows), d)

    return abs(Fᵀw_dot_d - w_dot_Fd) / abs(w_dot_Fd)
end

@testset "Adjoint of halo filling" begin
    locations = ((Center, Center), (Face, Center), (Center, Face), (Face, Face))
    @testset "$topology, $LX, $LY" for topology in ((Bounded, Bounded, Flat), (Periodic, Bounded, Flat), (Periodic, Periodic, Flat)),
                                       (LX, LY) in locations
        grid = RectilinearGrid(arch; size = (7, 5), halo = (3, 3), x = (0, 1), y = (0, 1), topology)
        field, shadow = Field{LX, LY, Nothing}(grid), Field{LX, LY, Nothing}(grid)
        @test halo_fill_adjoint_mismatch(field, shadow) < 1e-12
    end

    @testset "Tupled fill of $topology" for topology in ((Bounded, Bounded, Flat), (Periodic, Bounded, Flat))
        grid = RectilinearGrid(arch; size = (7, 5), halo = (3, 3), x = (0, 1), y = (0, 1), topology)
        tupled_fields() = (Field{Face, Center, Nothing}(grid), Field{Center, Center, Nothing}(grid), Field{Center, Center, Nothing}(grid))
        fields, shadows = tupled_fields(), tupled_fields()
        @test halo_fill_adjoint_mismatch(fields, shadows) < 1e-12
    end
end
