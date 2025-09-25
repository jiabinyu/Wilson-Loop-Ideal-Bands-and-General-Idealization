using Statistics

function flow_Moire_Full_decrease_Int_Trg_No_Smooth_No_Scale_one_step(P_sparse_list_as_list, dt)
    # Determine the number of states to keep from the trace of the first matrix.
    n = round(Int, tr(P_sparse_list_as_list[1]))

    test = true

    # Calculate projected first and second derivatives.
    @time laplacian_P_sparse_list_as_list = laplacian_morie_full(P_sparse_list_as_list)

    # Calculate the 'glist' of 2x2 matrices.
    Trglist = zeros(ComplexF64, length(klist))
    @time for ik in 1:length(klist)
        P_ik = numerical_sparse(P_sparse_list_as_list[ik])
        Trglist[ik] = -0.5 * tr(P_ik * laplacian_P_sparse_list_as_list[ik])
    end
    
    Int_Trg_Over_2pi = mean(Trglist) * det([bM1 bM2]) / (2 * pi)

    # Calculate the new list of matrices for the next iteration.
    P_sparse_list_as_list_new = [];
    @time for ik in 1:length(klist)
        # Calculate the update matrix ΔP based on deviations from the target.
        ΔP = laplacian_P_sparse_list_as_list[ik]

        # Find the eigensystem of the updated matrix.
        # Using Hermitian() is good practice for stability if the matrix is Hermitian.
        H_updated = P_sparse_list_as_list[ik] .+ dt .* ΔP .+ 10 .* sparse_identity_matrix
        vals, vecs = eigs(H_updated; nev=n+1, which=:LM, tol=1e-14, maxiter=100000); 
        # Get the eigenvectors corresponding to the 'n' largest eigenvalues.
        sort_idx = sortperm(real.(vals)) 
        V_top_n = vecs[:, sort_idx[end-n+1:end] ]

        # Reconstruct the new matrix as a projector onto the top 'n' states.
        push!(P_sparse_list_as_list_new, sparse(V_top_n * V_top_n'))

        if abs(vals[sort_idx[end-n]] - vals[sort_idx[end-n+1]]) < criterion
            test = false
        end
    end

    if TR_check
        P_sparse_list_as_list_new = P_moire_full_list_symmetrize_TR(P_sparse_list_as_list_new)
    end

    return P_sparse_list_as_list_new, Trglist, test
end

function flow_Moire_Full_decrease_Int_Trg_No_Smooth_No_Scale(P_initial_sparse_list_as_list ,dt)
    error = Inf # Initialize with a large value to ensure the loop starts
    stepcounting = 0
    P_sparse_list_as_list_NEW = deepcopy(P_initial_sparse_list_as_list) # Initialize NEW with the starting state
    P_sparse_list_as_list = deepcopy(P_initial_sparse_list_as_list)
    # Pre-calculate the determinant factor, as it's constant within the loop
    det_factor = det([bM1'/L; bM2'/L])

    test = true

    println("Starting iterative flow...")
    # --- Main Loop ---
    # Loop until the maximum change between iterations is below the threshold
    while error > 1e-8 && test
        stepcounting += 1

        P_sparse_list_as_list = P_sparse_list_as_list_NEW

        # Perform one step of the flow calculation to get the next state
        @time P_sparse_list_as_list_NEW, Trglist, test = flow_Moire_Full_decrease_Int_Trg_No_Smooth_No_Scale_one_step(P_sparse_list_as_list, dt)

        error = maximum([ maximum( abs.(P_sparse_list_as_list_NEW[i] .- P_sparse_list_as_list[i]) ) for i in 1:length(klist) ]) # Calculate the maximum absolute change
         
        # Calculate the integrated trace of glist
        IntTrg = real(sum(Trglist)  * (1 / (2 * pi)) * det_factor)

        # Print the status for this step using formatted printing
        @printf "Step: %10d   IntTrg: %-10.10f   Error: %-10.10e   Max_Trg: %-10.10e Min_Trg: %-10.10e\n" stepcounting IntTrg error maximum(real.(glist[:,1,1] .+ glist[:,2,2])) minimum(real.(glist[:,1,1] .+ glist[:,2,2]))
        flush(stdout);

        if stepcounting % 400 == 0
            # Save the current state to a file every 1000 steps
            P_sparse_list_NEW = zeros(ComplexF64, length(klist), size(Ubasislist,2),  size(Ubasislist,2))
            for i1 in 1:length(klist)
                P_sparse_list_NEW[i1, :, :] .= P_sparse_list_as_list_NEW[i1]
            end
            h5write("flow_state.h5", "/Plist_step_$stepcounting", P_sparse_list_NEW)
            h5write("flow_state.h5", "/Trglist_step_$stepcounting", Trglist)
        end

    end
    return PlistNEW, Trglist
end