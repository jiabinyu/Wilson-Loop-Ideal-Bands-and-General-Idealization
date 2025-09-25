import Pkg; 
Pkg.add("BenchmarkTools")
Pkg.add("LoopVectorization")
Pkg.add("LinearAlgebra")
Pkg.add("Random")
Pkg.add("FFTW")
Pkg.add("Printf")
Pkg.add("Arpack")
flush(stdout);

runfolder = ARGS[1]

@time include( runfolder * "/" * "Parameters.jl" )
println("Parameters.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

@time include( HFfilesfolder * "/" * "Generic_Functions.jl");
println("Generic_Functions.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

@time include( HFfilesfolder * "/" * "Initial_set_up.jl");
println("Initial_set_up.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

if flow_choice < 5

        @time include( HFfilesfolder * "/" * "Flow_Functions.jl");
        println("Flow_Functions.jl included.");
        println(" ");
        println(" ");
        println(" ");
        println(" ");
        flush(stdout);

        @time include( HFfilesfolder * "/" * "Flow_Functions_dynamical_target_g.jl");
        println("Flow_Functions_dynamical_target_g.jl included.");
        println(" ");
        println(" ");
        println(" ");
        println(" ");
        flush(stdout);

        @time include( HFfilesfolder * "/" * "Flow_Functions_decrease_Int_Trg.jl");
        println("Flow_Functions_decrease_Int_Trg.jl included.");
        println(" ");
        println(" ");
        println(" ");
        println(" ");
        flush(stdout);

        @time include( HFfilesfolder * "/" * "Flow_Functions_decrease_Int_Trg_No_Smooth.jl");
        println("Flow_Functions_decrease_Int_Trg_No_Smooth.jl included.");
        println(" ");
        println(" ");
        println(" ");
        println(" ");
        flush(stdout);
end


@time include( HFfilesfolder * "/" * "Derivative_Functions_Moire_Full.jl");
println("Derivative_Functions_Moire_Full.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

@time include( HFfilesfolder * "/" * "Flow_Functions_Moire_Full_Decrease_Int_Trg_No_Smooth.jl");
println("Flow_Functions_Moire_Full_Decrease_Int_Trg_No_Smooth.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

@time include( HFfilesfolder * "/" * "Flow_Functions_Moire_Full_dynamical_target_g.jl");
println("Flow_Functions_Moire_Full_dynamical_target_g.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

@time include( HFfilesfolder * "/" * "Flow_Functions_Moire_Full_target_g.jl");
println("Flow_Functions_Moire_Full_target_g.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

@time include( HFfilesfolder * "/" * "Flow_Functions_Moire_Full_Monotonic_dynamical_target_g.jl");
println("Flow_Functions_Moire_Full_Monotonic_dynamical_target_g.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

@time include( HFfilesfolder * "/" * "Flow_Functions_Moire_Full_Monotonic_dynamical_target_g_sqrt.jl");
println("Flow_Functions_Moire_Full_Monotonic_dynamical_target_g_sqrt.jl included.");
println(" ");
println(" ");
println(" ");
println(" ");
flush(stdout);

dt = 1/wb * dtscale;  # Time step for the flow

# flatband_eigenvecs = zeros(ComplexF64, length(klist), 2*size(Qset,1), 2)

# @time @threads for ik in 1:length(klist)
#     k = klist[ik]
#     h_matrix = Hermitian(h(k,  w0, w1, theta))
#     F = eigen(h_matrix)
#     sort_idx = sortperm(real.(F.values))    
#     flatband_eigenvecs[ik,:,:] = (F.vectors)[:,sort_idx[size(Qset,1):size(Qset,1)+1]]
# end
# println("Diagonalization of the single-particle Hamiltonian completed.");
# println(" ");
# println(" ");
# println(" ");
# println(" ");
# flush(stdout);

# Ptilde_initial_list = zeros(ComplexF64, length(klist), size(Ubasislist,3),  size(Ubasislist,3))
# for (ik, k) in enumerate(klist)
#     R=Ubasislist[ik,:,:]'*flatband_eigenvecs[ik,:,:]
#     Ptilde_initial_list[ik,:,:] = R * R'
# end

Rcutoffmesh = create_Rcutoff_mesh(L, Rcutoff);

if flow_choice == 1
        Ptilde_list_final , glist_final = flow_to_target_g(Ptilde_initial_list , targetglist, targetvlist, dt, Rcutoffmesh)
        h5write("flow_state.h5", "/Ptilde_list_final", Ptilde_list_final)
        h5write("flow_state.h5", "/glist_final", glist_final)
elseif flow_choice == 2
        Ptilde_list_final , glist_final = flow_to_dynamical_target_g(Ptilde_initial_list , dt, Rcutoffmesh)
        h5write("flow_state.h5", "/Ptilde_list_final", Ptilde_list_final)
        h5write("flow_state.h5", "/glist_final", glist_final)
elseif flow_choice == 3
        Ptilde_list_final , glist_final = flow_decrease_Int_Trg(Ptilde_initial_list , dt, Rcutoffmesh)
        h5write("flow_state.h5", "/Ptilde_list_final", Ptilde_list_final)
        h5write("flow_state.h5", "/glist_final", glist_final)
elseif flow_choice == 4
        Ptilde_list_final , Trglist_final = flow_decrease_Int_Trg_No_Smooth_No_Scale(Ptilde_initial_list ,dt)
        h5write("flow_state.h5", "/Ptilde_list_final", Ptilde_list_final)
        h5write("flow_state.h5", "/Trglist_final", Trglist_final)
elseif flow_choice == 5
        println("Chosen flow: flow_Moire_Full_decrease_Int_Trg_No_Smooth_No_Scale");
        P_list_final_as_list , Trglist_final = flow_Moire_Full_decrease_Int_Trg_No_Smooth_No_Scale(P_initial_sparse_list_as_list ,dt)
        U_list = convert_P_list_as_list_to_U_list(P_list_final_as_list)
        h5write("flow_state.h5", "/Ulist_final", U_list)
        h5write("flow_state.h5", "/Trglist_final", Trglist)
elseif flow_choice == 6
        println("Chosen flow: flow_Moire_full_to_dynamical_target_g");
        P_list_final_as_list , glist_final = flow_Moire_full_to_dynamical_target_g(P_initial_sparse_list_as_list ,dt, Rcutoffmesh)
        U_list = convert_P_list_as_list_to_U_list(P_list_final_as_list)
        h5write("flow_state.h5", "/Ulist_final", U_list)
        h5write("flow_state.h5", "/glist_final", glist_final)
elseif flow_choice == 7
        println("Chosen flow: flow_Moire_full_to_target_g");
        P_list_final_as_list , glist_final = flow_Moire_full_to_target_g(P_initial_sparse_list_as_list ,dt, Rcutoffmesh, targetglist, targetvlist)
        U_list = convert_P_list_as_list_to_U_list(P_list_final_as_list)
        h5write("flow_state.h5", "/Ulist_final", U_list)
        h5write("flow_state.h5", "/glist_final", glist_final)
elseif flow_choice == 8
        println("Chosen flow: flow_Moire_full_to_monotonic_dynamical_target_g");
        P_list_final_as_list , glist_final = flow_Moire_full_to_monotonic_dynamical_target_g(P_initial_sparse_list_as_list ,dt, Rcutoffmesh)
        U_list = convert_P_list_as_list_to_U_list(P_list_final_as_list)
        h5write("flow_state.h5", "/Ulist_final", U_list)
        h5write("flow_state.h5", "/glist_final", glist_final)
elseif flow_choice == 9
        println("Chosen flow: flow_Moire_full_to_monotonic_dynamical_target_g_sqrt");
        P_list_final_as_list , glist_final = flow_Moire_full_to_monotonic_dynamical_target_g_sqrt(P_initial_sparse_list_as_list ,dt, Rcutoffmesh)
        U_list = convert_P_list_as_list_to_U_list(P_list_final_as_list)
        h5write("flow_state.h5", "/Ulist_final", U_list)
        h5write("flow_state.h5", "/glist_final", glist_final)
elseif flow_choice == 10
        println("Chosen flow: flow_Moire_full_to_target_g with target g from initial");
        # Calculate projected first and second derivatives.
        @time Pdxlist, Pdylist, Pdxxlist, Pdxylist, Pdyxlist, Pdyylist = finite_derivative_moire_full_6(P_initial_sparse_list_as_list)
        glist = zeros(ComplexF64, length(klist), 2, 2)
        @time for ik in 1:length(klist)
                P_ik = P_initial_sparse_list_as_list[ik]
                g11 = tr(P_ik * Pdxxlist[ik])
                g12 = tr(P_ik * Pdxylist[ik])
                g21 = tr(P_ik * Pdyxlist[ik])
                g22 = tr(P_ik * Pdyylist[ik])
                glist[ik, :, :] = -0.5 .* [g11 g12; g21 g22]
        end
        glist_smooth = smooth_g_or_P(glist, L, Rcutoffmesh)
        Trglist_smooth = glist_smooth[:,1,1] .+ glist_smooth[:,2,2];
        Int_Trg_smooth_Over_2pi = mean(Trglist_smooth) * det([bM1 bM2]) / (2 * pi)
        target_g_list = 0 .* deepcopy(glist)
        for i in 1:length(klist)
                target_g_list[i, :,:] =  (Trglist_smooth[i]/2) .* I(2) ./ Int_Trg_smooth_Over_2pi * Int_Trg_target_Over_2pi
        end
        target_v_list = zeros(ComplexF64, length(klist), 2)
        for ik in 1:length(klist)
                sum_gdx = zeros(eltype(target_g_list[1,:,:]), size(target_g_list[1,:,:]))
                sum_gdy = zeros(eltype(target_g_list[1,:,:]), size(target_g_list[1,:,:]))
                for ib in eachindex(blist)
                g_indexed = target_g_list[kbSindextab[ik, ib, 1], :, :]
                sum_gdx .+= blist[ib][1] .* g_indexed
                sum_gdy .+= blist[ib][2] .* g_indexed
                end
                gdx = wb * sum_gdx
                gdy = wb * sum_gdy
                target_v_list[ik,:] = [gdx[1, 1] + gdy[2, 1], gdx[1, 2] + gdy[2, 2]]
        end

        P_list_final_as_list , glist_final = flow_Moire_full_to_target_g(P_initial_sparse_list_as_list ,dt, Rcutoffmesh, target_g_list, target_v_list)
        U_list = convert_P_list_as_list_to_U_list(P_list_final_as_list)
        h5write("flow_state.h5", "/Ulist_final", U_list)
        h5write("flow_state.h5", "/glist_final", glist_final)
else
        println("flow_choice > 10 not ready yet")
end



println(" ");
flush(stdout);