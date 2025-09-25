using SparseArrays, LinearAlgebra
using Arpack  # provides eigs()
using Statistics
using FFTW
using Base.Threads
using Printf      # For formatted printing

bM1 = h5read("$(set_up_file)","/bM1");
bM2 = h5read("$(set_up_file)","/bM2");

# aM vectors
B = hcat(bM1, bM2)
A = 2π * inv(B)'     # Transpose of inverse
aM1 = A[:, 1]
aM2 = A[:, 2]

Qset_prepare = permutedims(h5read("$(set_up_file)","/Qset"),(2,1));
Qset = []
for i in 1:size(Qset_prepare,1)
    push!(Qset, Qset_prepare[i,:])
end

klist_prepare = permutedims(h5read("$(set_up_file)","/klist"),(2,1));
klist = []
for i in 1:size(klist_prepare,1)
    push!(klist, klist_prepare[i,:])
end
k_center = h5read("$(set_up_file)","/klist_center");
k_center_in_bM1_bM2 = [ dot(aM1, k_center) , dot(aM2, k_center) ]/2/pi


L = round(Int64, sqrt(length(klist)))
blist = [rot2d(2 * pi * n / 6) * (bM1 / L) for n in 0:5]
wb = 1 / sum(b[1]^2 for b in blist)

println("R_cutoff_in_aM1_norm = ", R_cutoff_in_aM1_norm);
Rcutoff = R_cutoff_in_aM1_norm * norm(aM1)

println("rate_adjusting_scale = ", rate_adjusting_scale);
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

internal_dim_per_Q = round(Int64, real(h5read("$(set_up_file)","/internal_dim_per_Q")));

function Smat(G)
    # Determine the size of the individual blocks
    block_rows, block_cols = internal_dim_per_Q, internal_dim_per_Q

    num_q_elements = length(Qset)
    # Initialize a large zero matrix for the entire Smat
    # The total dimensions will be (num_q_elements * block_rows) x (num_q_elements * block_cols)
    Smat_result = zeros(ComplexF64,num_q_elements * block_rows, num_q_elements * block_cols)

    # Loop through Qset for G1 and G2 to populate the blocks
    for (idx1, Q1) in enumerate(Qset)
        for (idx2, Q2) in enumerate(Qset)
            # Check the condition G1 + G == G2 numerically
            if norm(Q1 .+ G .- Q2) < 1e-5
                # Calculate the start and end indices for the current block
                row_start = (idx1 - 1) * block_rows + 1
                row_end = idx1 * block_rows
                col_start = (idx2 - 1) * block_cols + 1
                col_end = idx2 * block_cols

                # println([row_start, row_end, col_start, col_end]);
                # Place PM_val into the corresponding block
                Smat_result[row_start:row_end, col_start:col_end] = I(block_rows) 
            end
        end
    end
    return Smat_result
end

SmatGlist = [
    [0.0, 0.0],
    bM1,
    bM2,
    bM1 + bM2,
    bM1 - bM2,
    -bM1,
    -bM2,
    -bM1 - bM2,
    -bM1 + bM2
]

Smatlist = [Smat(G) for G in SmatGlist]

Smat_sparse_list = [sparse(Smat(G)) for G in SmatGlist]

targetglist_prepare = permutedims(h5read("$(set_up_file)","/targetglist"),(3,2,1));
targetglist = zeros(ComplexF64, size(targetglist_prepare))
for i1 in 1:size(targetglist_prepare, 1), i2 in 1:size(targetglist_prepare, 2), i3 in 1:size(targetglist_prepare, 3)
    if isa(targetglist_prepare[i1, i2, i3], NamedTuple)
        targetglist[i1, i2, i3] = targetglist_prepare[i1, i2, i3].Re + im * targetglist_prepare[i1, i2, i3].Im
    else
        targetglist[i1, i2, i3] = targetglist_prepare[i1, i2, i3]
    end
end

Trg_target_list = targetglist[:,1,1] .+ targetglist[:,2,2];
Int_Trg_target_Over_2pi = mean(Trg_target_list) * det([bM1 bM2]) / (2 * pi)
println("Int_Trg_target_Over_2pi = ", Int_Trg_target_Over_2pi);
flush(stdout);

glist = 0 .* deepcopy(targetglist)

targetvlist_prepare = permutedims(h5read("$(set_up_file)","/targetvlist"),(2,1));
targetvlist = zeros(ComplexF64, size(targetvlist_prepare))
for i1 in 1:size(targetvlist_prepare, 1), i2 in 1:size(targetvlist_prepare, 2)
        if isa(targetvlist_prepare[i1, i2], NamedTuple)
            targetvlist[i1, i2] = targetvlist_prepare[i1, i2].Re + im * targetvlist_prepare[i1, i2].Im
        else
            targetvlist[i1, i2] = targetvlist_prepare[i1, i2]
        end
end


@time Ubasislist_prepare = permutedims(h5read("$(set_up_file)","/Ubasislist"),(3,2,1));
println("Ubasislist: imported")
println(size(Ubasislist_prepare))
flush(stdout);

Ubasislist = zeros(ComplexF64, size(Ubasislist_prepare))
@time for i1 in 1:size(Ubasislist_prepare, 1), i2 in 1:size(Ubasislist_prepare, 2)
    for i3 in 1:size(Ubasislist_prepare, 3)
        Ubasislist[i1, i2, i3] = Ubasislist_prepare[i1, i2, i3].Re + im * Ubasislist_prepare[i1, i2, i3].Im
    end
end
println("Ubasislist: generated", size(Ubasislist))
flush(stdout);

if check_existence_of_section_h5("flow_state_initial.h5", "/P_initial_list")
    P_initial_list = h5read("flow_state_initial.h5", "/P_initial_list");
elseif check_existence_of_section_h5("flow_state_initial.h5", "/U_initial_list")
    P_initial_list = zeros(ComplexF64, length(klist), size(Ubasislist,2),  size(Ubasislist,2))
    U_initial_list = h5read("flow_state_initial.h5", "/U_initial_list");
    for ik in 1:length(klist)
        P_initial_list[ik, :, :] = U_initial_list[ik, :, :] * U_initial_list[ik, :, :]'
    end
elseif check_existence_of_section_h5("$(set_up_file)", "/PtildelistInitial")
    Ptilde_initial_list_prepare = permutedims(h5read("$(set_up_file)","/PtildelistInitial"),(3,2,1));
    Ptilde_initial_list = zeros(ComplexF64, length(klist), size(Ubasislist,3),  size(Ubasislist,3))
    for i1 in 1:size(Ptilde_initial_list_prepare, 1), i2 in 1:size(Ptilde_initial_list_prepare, 2), i3 in 1:size(Ptilde_initial_list_prepare, 3)
        Ptilde_initial_list[i1, i2, i3] = Ptilde_initial_list_prepare[i1, i2, i3].Re + im * Ptilde_initial_list_prepare[i1, i2, i3].Im
    end
    P_initial_list = zeros(ComplexF64, length(klist), size(Ubasislist,2),  size(Ubasislist,2))
    for i1 in 1:size(P_initial_list, 1)
        P_initial_list[i1, :, :] = Ubasislist[i1, :, :] * Ptilde_initial_list[i1, :, :] * Ubasislist[i1, :, :]'
    end
elseif check_existence_of_section_h5("$(set_up_file)", "/U_initial_list")
    U_initial_list_prepare = permutedims(h5read("$(set_up_file)","/U_initial_list"),(3,2,1));
    U_initial_list = zeros(ComplexF64, size(U_initial_list_prepare))
    @time for i1 in 1:size(U_initial_list_prepare, 1), i2 in 1:size(U_initial_list_prepare, 2), i3 in 1:size(U_initial_list_prepare, 3)
        U_initial_list[i1, i2, i3] = U_initial_list_prepare[i1, i2, i3].Re + im * U_initial_list_prepare[i1, i2, i3].Im
    end
    P_initial_list = zeros(ComplexF64, length(klist), size(Ubasislist,2),  size(Ubasislist,2))
    for ik in 1:length(klist)
        P_initial_list[ik, :, :] = U_initial_list[ik, :, :] * U_initial_list[ik, :, :]'
    end
end

P_initial_sparse_list_as_list = []
for i1 in 1:size(P_initial_list, 1)
    push!(P_initial_sparse_list_as_list, sparse(P_initial_list[i1, :, :]))
end

println("P_initial_list: generated", size(P_initial_list))

# U_initial_sparse_list_as_list = []
# n = round(Int64, tr(P_initial_list[1, :, :]));
# for i1 in 1:size(P_initial_list, 1)
#     vals, vecs = eigs(P_initial_sparse_list_as_list[i1]; nev=n+1, which=:LM); 
#     sort_idx = sortperm(real.(vals)) 
#     V_top_n = vecs[:, sort_idx[end-n+1:end] ]
#     push!(U_initial_sparse_list_as_list, sparse(V_top_n))
# end

#println("U_initial_sparse_list_as_list: generated", size(U_initial_sparse_list_as_list))


println("P_initial_sparse_list_as_list: generated", size(P_initial_sparse_list_as_list))

if TR_check
    TR_rep_list_prepare = permutedims(h5read("$(set_up_file)","/TR_rep"),(3,2,1));
    TR_rep_list = zeros(ComplexF64, length(klist), size(Ubasislist,3),  size(Ubasislist,3))
    for i1 in 1:size(TR_rep_list_prepare, 1), i2 in 1:size(TR_rep_list_prepare, 2), i3 in 1:size(TR_rep_list_prepare, 3)
        TR_rep_list[i1, i2, i3] = TR_rep_list_prepare[i1, i2, i3].Re + im * TR_rep_list_prepare[i1, i2, i3].Im
    end
    if flow_choice > 4
        TR_moire_full = zeros(ComplexF64, size(Ubasislist, 2), size(Ubasislist, 2))
        TR_moire_full_prepare = permutedims(h5read("$(set_up_file)","/TR_moire_full"),(2,1));
        for i1 in 1:size(TR_moire_full_prepare, 1), i2 in 1:size(TR_moire_full_prepare, 2)
            TR_moire_full[i1, i2] = TR_moire_full_prepare[i1, i2]
        end
        TR_moire_full = sparse(TR_moire_full)
    end
end

println("eigen test")
mat_temp = P_initial_list[1, :, :];
@time eigen(mat_temp);
@time λ, v = eigen(mat_temp);
sort_idx = sortperm(real.(λ)) 
vals = λ[sort_idx];
vecs = v[:, sort_idx];
mat_sparse = sparse(mat_temp);
println("sparse eigs test")
@time eigs(mat_sparse; nev=2, which=:LM);
@time λ_1, v_1 = eigs(mat_sparse; nev=2, which=:LM);
sort_idx = sortperm(real.(λ_1)) 
vals_1 = λ_1[sort_idx];
vecs_1 = v_1[:, sort_idx];
println("eigen vs eigs:")
println(maximum(abs.(vals_1[end-1:end] - vals[end-1:end])))
println(maximum(abs.(vecs_1[:, end:end] * vecs_1[:, end:end]' - vecs[:, end:end] * vecs[:, end:end]')))
println("this may not be zero as the null vectors are highly degenerate:", maximum(abs.(vecs_1[:, end-1:end-1] * vecs_1[:, end-1:end-1]' - vecs[:, end-1:end-1] * vecs[:, end-1:end-1]')))
println("test end.")
flush(stdout);

println("matrix multiplication test")
@time mat1 = Smatlist[3];
@time mat2 = P_initial_list[2, :, :];
@time mat1' * mat2 * mat1;
@time A_test = Smatlist[2]' * P_initial_list[1, :, :] * Smatlist[2];
@time B_test = 0 .* deepcopy(A_test);
@time B_test = Smatlist[3]' * P_initial_list[2, :, :] * Smatlist[3];
@time C_test = 0 .* deepcopy(B_test);
println("test end.")
flush(stdout);

println("sparse matrix multiplication test")
@time mat1_sparse = Smat_sparse_list[5];
@time mat2_sparse = P_initial_sparse_list_as_list[30];
@time mat1_sparse' * mat2_sparse * mat1_sparse;
@time Smat_sparse_list[2]' * P_initial_sparse_list_as_list[34] * Smat_sparse_list[2];
println("test end.")
flush(stdout);

# println("sparse matrix multiplication test")
# @time A_vec = Smat_sparse_list[5]' * U_initial_sparse_list_as_list[74] ;
# @time A_mat = A_vec * A_vec';
# @time A_vec = Smat_sparse_list[2]' * U_initial_sparse_list_as_list[34] ;
# @time A_mat = A_vec * A_vec';
# println("test end.")
# flush(stdout);

sparse_identity_matrix = sparse(1.0 .* I(size(P_initial_list[1, :, :], 1)))




function get_k_inBZ(k)

    # Apply Modulo 1 to the coefficients
    c1_mod = mod( dot(aM1, k) /2/pi - k_center_in_bM1_bM2[1] + 1/2 + 1e-6, 1) + k_center_in_bM1_bM2[1] - 1/2 - 1e-6
    c2_mod = mod( dot(aM2, k) /2/pi - k_center_in_bM1_bM2[2] + 1/2 + 1e-6, 1) + k_center_in_bM1_bM2[2] - 1/2 - 1e-6

    # Reconstruct the vector in the BZ
    return c1_mod .* bM1 .+ c2_mod .* bM2 # Use bM1 and bM2 for the reconstruction
end

@time ( k = klist[1]; # Example k from klist
b = blist[1]; # Example b from blist
kplusb = k + b;        
kplusbinBZ = get_k_inBZ(kplusb);
index = findfirst(x -> norm(x - kplusbinBZ)<1e-6, klist); )
println("test 1: done")
flush(stdout);

@time ( k = klist[2]; # Example k from klist
b = blist[2]; # Example b from blist
kplusb = k + b;        
kplusbinBZ = get_k_inBZ(kplusb);
index = findfirst(x -> norm(x - kplusbinBZ)<1e-6, klist); )
println("test 2: done")
flush(stdout);

kbSindextab = zeros(Int64,(length(klist),length(blist),2)) # Initialize an empty array to store the results
@time for (ik,k) in enumerate(klist)
    for (ib,b) in enumerate(blist)
        kplusb = k + b
        
        kplusbinBZ = get_k_inBZ(kplusb)

        index = findfirst(x -> norm(x - kplusbinBZ)<1e-6, klist) 
        if isnothing(index)
            println("index :", [ik,ib,G])
        end       

        G = kplusb - kplusbinBZ
        
        Smatindex = findfirst(s -> norm(s -  G) < 1e-6 , SmatGlist)
        if isnothing(Smatindex)
            println("Smatindex :", [ik,ib,G])
        end

        kbSindextab[ik, ib, 1] = index
        kbSindextab[ik, ib, 2] = Smatindex

    end
end

println("kbSindextab: done")
flush(stdout);


k_mk_Sindextab = zeros(Int64,(length(klist),2)) # Initialize an empty array to store the results
@time for (ik,k) in enumerate(klist)
        mk = -k
        
        kmkinBZ = get_k_inBZ(mk)

        index = findfirst(x -> norm(x - kmkinBZ)<1e-6, klist) 
        if isnothing(index)
            println("index :", [ik])
        end       

        G = mk - kmkinBZ
        
        Smatindex = findfirst(s -> norm(s -  G) < 1e-6 , SmatGlist)
        if isnothing(Smatindex)
            println("Smatindex :", [ik,G])
        end

        k_mk_Sindextab[ik, 1] = index
        k_mk_Sindextab[ik, 2] = Smatindex
end
println("k_mk_Sindextab: done")
flush(stdout);

function create_Rcutoff_mesh(L, Rcutoff)
    
    offset = round(Int, -(L - 1) / 2)

    centered_mod(n) = mod(n - offset, L) + offset

    # Use an array comprehension to build the L x L matrix.
    Rcutoffmesh = [
        let # `let` creates a local scope for intermediate variables
            # Map grid indices (i,j) to centered integer coefficients.
            n1 = centered_mod(i - 1)
            n2 = centered_mod(j - 1)

            # Construct the real-space lattice vector.
            R = n1 * aM1 + n2 * aM2

            # The value is 1 if the vector's norm is within the cutoff, else 0.
            norm(R) <= Rcutoff + 1e-5 ? 1 : 0
        end
        for i in 1:L, j in 1:L # Iterate over the L x L grid
    ]

    return Rcutoffmesh
end


function smooth_g_or_P(glist, L, Rcutoffmesh)
    # Get the dimension of the inner matrices (e.g., M x M)
    M = size(glist[1, :, :], 1)

    # --- Step 1: Reshape data for efficient slicing ---
    # Convert the Vector of Matrices into a single 4D array of size (L, L, M, M).
    # This structure is much more efficient for the required operations in Julia.
    gmesh = zeros(eltype(glist[1, :, :]), L, L, M, M)
    for i in 1:L, j in 1:L
        # Map the 2D grid index (i,j) to the linear index of glist
        idx = (i - 1) * L + j
        gmesh[i, j, :, :] = glist[idx, :, :]
    end

    # Initialize the output array
    gmeshSmooth_4d = 0 .* deepcopy(gmesh)

    gmesh_FT = fft(gmesh, (1, 2))  # Perform FFT over the first two dimensions

    gmesh_FT_cutoff = 0 .* deepcopy(gmesh_FT)

    # --- Step 2: Apply filter to each component ---
    # Loop over the components (m1, m2) of the inner M x M matrices
    for m1 in 1:M, m2 in 1:M
        # Extract the L x L slice corresponding to this component
        gmesh_FT_cutoff[:, :, m1, m2] = Rcutoffmesh .* gmesh_FT[:, :, m1, m2]
    end

    gmeshSmooth_4d = ifft(gmesh_FT_cutoff, (1, 2))  # Perform inverse FFT over the first two dimensions

    # --- Step 3: Flatten the result back to a vector of matrices ---
    gmeshSmooth_flat = zeros(eltype(glist[1,:,:]), L * L, M, M)
    for i in 1:L, j in 1:L
        idx = (i - 1) * L + j
        gmeshSmooth_flat[idx, :, :] = gmeshSmooth_4d[i, j, :, :]
    end

    return gmeshSmooth_flat
end
