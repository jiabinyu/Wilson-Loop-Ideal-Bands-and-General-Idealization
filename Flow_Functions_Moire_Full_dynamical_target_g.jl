using Statistics



function flow_Moire_full_to_dynamical_target_g_one_step(P_sparse_list_as_list, dt, Rcutoffmesh)
    # Determine the number of states to keep from the trace of the first matrix.
    n = round(Int, tr(P_sparse_list_as_list[1]))
    diff = 1
    test = true
    # Smooth the input matrices before calculating derivatives.
    @time P_smooth_sparse_list_as_list = P_sparse_list_as_list;
    #smooth_moire_full_P_list(P_sparse_list_as_list, L, Rcutoffmesh)

    # Calculate projected first and second derivatives.
    @time Pdxlist, Pdylist, Pdxxlist, Pdxylist, Pdyxlist, Pdyylist = finite_derivative_moire_full_6(P_smooth_sparse_list_as_list)

    # Calculate the 'glist' of 2x2 matrices.
    # Note: This uses the original, non-smoothed Plist.
    glist = zeros(ComplexF64, length(klist), 2, 2)
    @time for ik in 1:length(klist)
        P_ik = P_sparse_list_as_list[ik]
        g11 = tr(P_ik * Pdxxlist[ik])
        g12 = tr(P_ik * Pdxylist[ik])
        g21 = tr(P_ik * Pdyxlist[ik])
        g22 = tr(P_ik * Pdyylist[ik])
        glist[ik, :, :] = -0.5 .* [g11 g12; g21 g22]
    end

    # Smooth the newly created glist.
    glist_smooth = smooth_g_or_P(glist, L, Rcutoffmesh)

    # Calculate the 'vlist' of 2-element vectors.
    vlist = zeros(ComplexF64, length(klist), 2)
    for ik in 1:length(klist)
        sum_gdx = zeros(eltype(glist_smooth[1,:,:]), size(glist_smooth[1,:,:]))
        sum_gdy = zeros(eltype(glist_smooth[1,:,:]), size(glist_smooth[1,:,:]))
        for ib in eachindex(blist)
            g_indexed = glist_smooth[kbSindextab[ik, ib, 1], :, :]
            sum_gdx .+= blist[ib][1] .* g_indexed
            sum_gdy .+= blist[ib][2] .* g_indexed
        end
        gdx = wb * sum_gdx
        gdy = wb * sum_gdy
        vlist[ik,:] = [gdx[1, 1] + gdy[2, 1], gdx[1, 2] + gdy[2, 2]]
    end

    Trglist = glist[:,1,1] .+ glist[:,2,2];
    
    Int_Trg_Over_2pi = mean(Trglist) * det([bM1 bM2]) / (2 * pi)



    Trglist_smooth = glist_smooth[:,1,1] .+ glist_smooth[:,2,2];
    
    Int_Trg_smooth_Over_2pi = mean(Trglist_smooth) * det([bM1 bM2]) / (2 * pi)

    target_g_list_current = 0 .* deepcopy(glist)
    for i in 1:length(klist)
        target_g_list_current[i, :,:] =  (glist_smooth[i]/2) .* I(2) ./ Int_Trg_smooth_Over_2pi * Int_Trg_target_Over_2pi
    end

    # Calculate the 'vlist' of 2-element vectors.
    target_v_list_current = zeros(ComplexF64, length(klist), 2)
    for ik in 1:length(klist)
        sum_gdx = zeros(eltype(target_g_list_current[1,:,:]), size(target_g_list_current[1,:,:]))
        sum_gdy = zeros(eltype(target_g_list_current[1,:,:]), size(target_g_list_current[1,:,:]))
        for ib in eachindex(blist)
            g_indexed = target_g_list_current[kbSindextab[ik, ib, 1], :, :]
            sum_gdx .+= blist[ib][1] .* g_indexed
            sum_gdy .+= blist[ib][2] .* g_indexed
        end
        gdx = wb * sum_gdx
        gdy = wb * sum_gdy
        target_v_list_current[ik,:] = [gdx[1, 1] + gdy[2, 1], gdx[1, 2] + gdy[2, 2]]
    end

    # Calculate the new list of matrices for the next iteration.
    P_sparse_list_as_list_NEW = [];
    @time for ik in 1:length(klist)
        # Calculate the update matrix ΔP based on deviations from the target.
        ΔP = (target_v_list_current[ik,1] - vlist[ik,1]) .* Pdxlist[ik] +
             (target_v_list_current[ik,2] - vlist[ik,2]) .* Pdylist[ik] +
             (target_g_list_current[ik, 1, 1] - glist_smooth[ik,1, 1]) * Pdxxlist[ik] +
             (target_g_list_current[ik, 1, 2] - glist_smooth[ik,1, 2]) * Pdxylist[ik] +
             (target_g_list_current[ik, 2, 1] - glist_smooth[ik,2, 1]) * Pdyxlist[ik] +
             (target_g_list_current[ik, 2, 2] - glist_smooth[ik,2, 2]) * Pdyylist[ik]

        # Find the eigensystem of the updated matrix.
        # Using Hermitian() is good practice for stability if the matrix is Hermitian.
        H_updated = sparse(P_smooth_sparse_list_as_list[ik] .- dt .* ΔP .+ 10 .* sparse_identity_matrix)
        vals, vecs = eigs(H_updated; nev=n+1, which=:LM, tol=1e-14, maxiter=100000); 
        # Get the eigenvectors corresponding to the 'n' largest eigenvalues.
        sort_idx = sortperm(real.(vals)) 
        V_top_n = vecs[:, sort_idx[end-n+1:end] ]

        # Reconstruct the new matrix as a projector onto the top 'n' states.
        push!(P_sparse_list_as_list_NEW, sparse(V_top_n * V_top_n'))

	    if diff > abs(vals[sort_idx[end-n]] - vals[sort_idx[end-n+1]])
            diff = abs(vals[sort_idx[end-n]] - vals[sort_idx[end-n+1]]) 
        end
    end

    println("Maximum difference in nth and n+1th eigenvalues: ", diff)

    if diff < criterion
        test = false
    end

    # if abs(1 - diff) > 0.005
    #     dt_new = dt 
    # else
    #     dt_new = sqrt(dt^2 * 0.005 / abs(1-diff))
    # end
    if rate_adjusting_scale > 1e-10
        dt_new = sqrt(dt^2 * rate_adjusting_scale / abs(1-diff))
    else    
        dt_new = dt
    end
    println("Current time step size: ", dt, "; New time step size: ", dt_new)
    # dt_new = sqrt(dt^2 * 0.005 / abs(1-diff))

    # The original Mathematica code contained a large, commented-out section
    # which has been ignored in this translation.

    if TR_check
        P_sparse_list_as_list_NEW = P_moire_full_list_symmetrize_TR(P_sparse_list_as_list_NEW)
    end

    # Return the updated matrices and the calculated glist.
    return P_sparse_list_as_list_NEW, glist, target_g_list_current, test, dt_new
end

function flow_Moire_full_to_dynamical_target_g(P_initial_sparse_list_as_list ,dt, Rcutoffmesh)
    error = Inf # Initialize with a large value to ensure the loop starts
    stepcounting = 0
    P_sparse_list_as_list_NEW = deepcopy(P_initial_sparse_list_as_list) # Initialize NEW with the starting state
    P_sparse_list_as_list = [ ];
    # Pre-calculate the determinant factor, as it's constant within the loop
    det_factor = det([bM1'/L; bM2'/L])

    test = true

    println("Starting iterative flow...")
    # --- Main Loop ---
    # Loop until the maximum change between iterations is below the threshold

    dt_new = dt
    while error > 1e-8 && test
        stepcounting += 1

        if full_smooth_check
            # Plist = Moire_Full_Smoothen_P_return_Projector(PlistNEW, L, Rcutoffmesh)
            println("Not implemented yet: full_smooth")
        else    
            P_sparse_list_as_list = P_sparse_list_as_list_NEW;
        end

        # Perform one step of the flow calculation to get the next state
        @time P_sparse_list_as_list_NEW, glist, target_g_list_current, test, dt_new = flow_Moire_full_to_dynamical_target_g_one_step(P_sparse_list_as_list, dt_new, Rcutoffmesh)
        
        error = maximum([ maximum( abs.(P_sparse_list_as_list_NEW[i] .- P_sparse_list_as_list[i]) ) for i in 1:length(klist) ]) # Calculate the maximum absolute change

        derviation = det_factor * sum(vcat(abs.(glist - target_g_list_current)...).^2)

         
        # Calculate the integrated trace of glist
        IntTrg = real(sum(glist[:,1,1] .+ glist[:,2,2])  * (1 / (2 * pi)) * det_factor)

        # Print the status for this step using formatted printing
        @printf "Step: %10d   IntTrg: %-10.10f   Error: %-10.10e   Deviation: %-10.10e Max_Trg: %-10.10e Min_Trg: %-10.10e\n" stepcounting IntTrg error derviation maximum(real.(glist[:,1,1] .+ glist[:,2,2])) minimum(real.(glist[:,1,1] .+ glist[:,2,2]))
        flush(stdout);

        if stepcounting % 300 == 0
            # Save the current state to a file every certain steps
            # P_sparse_list_NEW = zeros(ComplexF64, length(klist), size(Ubasislist,2),  size(Ubasislist,2))
            # for i1 in 1:length(klist)
            #     P_sparse_list_NEW[i1, :, :] .= P_sparse_list_as_list_NEW[i1]
            # end
            n = round(Int, tr(P_sparse_list_as_list_NEW[1]))
            U_list = zeros(ComplexF64, length(klist), size(Ubasislist,2),  n)
            for ik in 1:length(klist)
                P_ik = P_sparse_list_as_list_NEW[ik]
                temp = P_ik .+ 10 * sparse_identity_matrix
                vals, vecs = eigs(temp; nev=n+1, which=:LM, tol=1e-14, maxiter=100000); 
                sort_idx = sortperm(real.(vals)) 
                V_top_n = vecs[:, sort_idx[end-n+1:end] ]
                Q, _ = qr(V_top_n)
                V_top_n_ON = Matrix(Q)
                U_list[ik, :, :] = V_top_n_ON
            end
            h5write("flow_state.h5", "/Ulist_step_$stepcounting", U_list)
            h5write("flow_state.h5", "/glist_step_$stepcounting", glist)
        end

    end
    return P_sparse_list_as_list_NEW , glist
end
