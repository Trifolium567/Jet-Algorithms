# %%
import data_handling
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import colormaps as cmaps
import four_vectors as fv
import numpy as np

# parse data
event_list = data_handling.events_from_file("data/jets.dat")

# %%
# ---------------------------------- INITIAL CLUSTER ----------------------------------
sample1 = event_list[0].make_cuts(True)  # True in first argument means make a copy
clustered_indices, clustered_four_vectors = sample1.kt_algorithm(-1, 1, 2)  # ty: ignore[missing-union-attribute]

fig = plt.figure()
ax3d = fig.add_subplot(projection="3d")
fig2, ax2d = plt.subplots()

colours = cmaps['tab20'].colors  # ty: ignore[missing-attribute]

unclustered = []
for i, cluster in enumerate(clustered_indices):
    if len(cluster) == 1:
        unclustered += cluster
    else:
        cluster_four_vectors = sample1.get_four_vectors(cluster)  # ty: ignore[missing-union-attribute]

        y = cluster_four_vectors.rapidity_array
        phi = cluster_four_vectors.azimuthal_angle_array
        p_T = cluster_four_vectors.p_T_array

        width = depth = 0.1
        bottom = np.zeros_like(p_T)

        ax3d.bar3d(y, phi, bottom, width, depth, p_T, shade=True,  # label=i,
                 color=colours[i])
        ax2d.scatter(y, phi, color=colours[i],)  # label=i, )


unclustered_four_vectors = sample1.get_four_vectors(unclustered)  # ty: ignore[missing-union-attribute]

y = unclustered_four_vectors.rapidity_array
phi = unclustered_four_vectors.azimuthal_angle_array
p_T = unclustered_four_vectors.p_T_array

# width = depth = 0.1
top = unclustered_four_vectors.p_T_array
bottom = np.zeros_like(top)
ax3d.bar3d(y, phi, bottom, width, depth, p_T, shade=True, color="grey",
         label="unclustered")
ax2d.scatter(y, phi, color="grey", label="unclustered")

# above was plotting the individual particles in the clusters.
# now plot the combined clusters.

# cut jets with p_T <= 20 GeV
# clustered_four_vectors = clustered_four_vectors[clustered_four_vectors.p_T_array > 20]

jets_p_T = clustered_four_vectors.p_T_array
jets_rapidity = clustered_four_vectors.rapidity_array
jets_phi = clustered_four_vectors.azimuthal_angle_array

ax2d.scatter(jets_rapidity, jets_phi, marker="x", color="black", alpha=0.4,
             label="combined jet")

bottom = np.zeros_like(jets_rapidity)
# width = depth = 0.1
ax3d.bar3d(jets_rapidity, jets_phi, 0, width, depth, jets_p_T, color="black",
           label="combined jet", alpha=0.2)

ax3d.set_title("Clustered Particles, R=1, k=-1")
ax3d.set_zlabel("p_T")
ax3d.set_ylabel("azimuthal angle")
ax3d.set_xlabel("rapidity")

ax2d.set_title("Clustered Particles, R=1, k=-1")
ax2d.set_xlabel("rapidity")
ax2d.set_ylabel("azimuthal angle")

ax3d.legend()
ax2d.legend()
plt.show()
# %%
# ------------------------------- COMPARE ALGORITHMS -------------------------------

# make cuts to the jets
for event in event_list: 
    event.make_cuts()

# get jets using different algorithms
cambridge_aachen_jets = fv.empty_fvarray()
kt_jets = fv.empty_fvarray()
anti_kt_jets = fv.empty_fvarray()

i = 0
R_value = 0.4
for event in event_list:  # use R = 1 for now
    _, c_a_clustered_fv = event.kt_algorithm(0, R_value, 2)
    _, kt_clustered_fv = event.kt_algorithm(1, R_value, 2)
    _, anti_kt_clustered_fv = event.kt_algorithm(-1, R_value, 2)
    cambridge_aachen_jets.append(c_a_clustered_fv)
    kt_jets.append(kt_clustered_fv)
    anti_kt_jets.append(anti_kt_clustered_fv)
    i += 1
    if i % 100 == 0:
        print(i)

# %%
# cut jets which have p_T < 20 GeV
cambridge_aachen_jets = cambridge_aachen_jets[cambridge_aachen_jets.p_T_array > 20]
kt_jets = kt_jets[kt_jets.p_T_array > 20]
anti_kt_jets = anti_kt_jets[anti_kt_jets.p_T_array > 20]

# %%
# plot distributions
n_bins = 30

# energy
kt_e_width = 2 * np.diff(np.percentile(kt_jets.E_array, [25, 75]))[0] \
                / len(kt_jets.E_array) ** (1 / 3)
n_bins_kt_e = int(np.ceil((kt_jets.E_array.max() - kt_jets.E_array.min()) / kt_e_width))
ca_e_width = 2 * np.diff(np.percentile(cambridge_aachen_jets.E_array, [25, 75]))[0] \
                / len(cambridge_aachen_jets.E_array) ** (1 / 3)  # optimal bin width
n_bins_ca_e = int(np.ceil((cambridge_aachen_jets.E_array.max()
                       - cambridge_aachen_jets.E_array.min()) / ca_e_width))
a_kt_e_width = 2 * np.diff(np.percentile(anti_kt_jets.E_array, [25, 75]))[0] \
                / len(anti_kt_jets.E_array) ** (1 / 3)
n_bins_a_kt_e = int(np.ceil((kt_jets.E_array.max() - kt_jets.E_array.min()) /
                            kt_e_width))


ca_e_hist, ca_e_edges = np.histogram(cambridge_aachen_jets.E_array, n_bins_ca_e)
ca_e_offset = ca_e_width / 2
# ca_e_edges = ca_e_edges[:-1] + ca_e_offset

kt_e_hist, kt_e_edges = np.histogram(kt_jets.E_array, n_bins_kt_e)
kt_e_offset = kt_e_width / 2
# kt_e_edges = kt_e_edges[:-1] + kt_e_offset

a_kt_e_hist, a_kt_e_edges = np.histogram(anti_kt_jets.E_array, n_bins_a_kt_e)
a_kt_e_offset = a_kt_e_width / 2
# a_kt_e_edges = a_kt_e_edges[:-1] + a_kt_e_offset

plt.hist(cambridge_aachen_jets.E_array, n_bins_ca_e, alpha=0.6,
         label=f"Cambridge-Aachen, R={R_value}")
plt.hist(kt_jets.E_array, n_bins_kt_e, alpha=0.6, label=f"$k_t$, R={R_value}")
plt.hist(anti_kt_jets.E_array, n_bins_a_kt_e, alpha=0.6,
         label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Energy for final state particles")
plt.xlabel("Energy / GeV")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

plt.stairs(ca_e_hist, ca_e_edges,
         label=f"Cambridge-Aachen, R={R_value}")
plt.stairs(kt_e_hist, kt_e_edges, label=f"$k_t$, R={R_value}")
plt.stairs(a_kt_e_hist, a_kt_e_edges, label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Energy for final state particles")
plt.xlabel("Energy / GeV")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

plt.plot(ca_e_edges[:-1] + ca_e_offset, ca_e_hist,
         label=f"Cambridge-Aachen, R={R_value}",)
plt.plot(kt_e_edges[:-1] + kt_e_offset, kt_e_hist, label=f"$k_t$, R={R_value}",)
plt.plot(a_kt_e_edges[:-1] + a_kt_e_offset, a_kt_e_hist,
         label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Energy for final state particles")
plt.xlabel("Energy / GeV")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

# transverse momentum
ca_p_T_width = 2 * np.diff(np.percentile(cambridge_aachen_jets.p_T_array, [25, 75]))[0]\
                / len(cambridge_aachen_jets.p_T_array) ** (1 / 3)  # optimal bin width
n_bins_ca_p_T = int(np.ceil((cambridge_aachen_jets.p_T_array.max()
                       - cambridge_aachen_jets.p_T_array.min()) / ca_p_T_width))
kt_p_T_width = 2 * np.diff(np.percentile(kt_jets.p_T_array, [25, 75]))[0] \
                / len(kt_jets.p_T_array) ** (1 / 3)
n_bins_kt_p_T = int(np.ceil((kt_jets.p_T_array.max() - kt_jets.p_T_array.min()) /
                            kt_p_T_width))
a_kt_p_T_width = 2 * np.diff(np.percentile(anti_kt_jets.p_T_array, [25, 75]))[0] \
                / len(anti_kt_jets.p_T_array) ** (1 / 3)
n_bins_a_kt_p_T = int(np.ceil((kt_jets.p_T_array.max() - kt_jets.p_T_array.min()) /
                              kt_p_T_width))

ca_p_T_hist, ca_p_T_edges = np.histogram(cambridge_aachen_jets.p_T_array, n_bins_ca_p_T)
ca_p_T_offset = ca_p_T_width / 2
# ca_p_T_edges = ca_p_T_edges[:-1] + ca_p_T_offset

kt_p_T_hist, kt_p_T_edges = np.histogram(kt_jets.p_T_array, n_bins_kt_p_T)
kt_p_T_offset = kt_p_T_width / 2
# kt_p_T_edges = kt_p_T_edges[:-1] + kt_p_T_offset

a_kt_p_T_hist, a_kt_p_T_edges = np.histogram(anti_kt_jets.p_T_array, n_bins_a_kt_p_T)
a_kt_p_T_offset = a_kt_p_T_width / 2
# a_kt_p_T_edges = a_kt_p_T_edges[:-1] + a_kt_p_T_offset

plt.plot(ca_p_T_edges[:-1] + ca_p_T_offset, ca_p_T_hist,
         label=f"Cambridge-Aachen, R={R_value}")
plt.plot(kt_p_T_edges[:-1] + kt_p_T_offset, kt_p_T_hist, label=f"$k_t$, R={R_value}")
plt.plot(a_kt_p_T_edges[:-1] + a_kt_p_T_offset, a_kt_p_T_hist,
         label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Transverse Momentum for final state particles")
plt.xlabel("$p_T$ / GeV")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

plt.stairs(ca_p_T_hist, ca_p_T_edges,
         label=f"Cambridge-Aachen, R={R_value}")
plt.stairs(kt_p_T_hist, kt_p_T_edges, label=f"$k_t$, R={R_value}")
plt.stairs(a_kt_p_T_hist, a_kt_p_T_edges, label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Transverse Momentum for final state particles")
plt.xlabel("$p_T$ / GeV")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

plt.plot(ca_p_T_edges[:-1] + ca_p_T_offset, ca_p_T_hist,
         label=f"Cambridge-Aachen, R={R_value}",)
plt.plot(kt_p_T_edges[:-1] + kt_p_T_offset, kt_p_T_hist, label=f"$k_t$, R={R_value}",)
plt.plot(a_kt_p_T_edges[:-1] + a_kt_p_T_offset, a_kt_p_T_hist,
         label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Transverse Momentum for final state particles")
plt.xlabel("$p_T$ / GeV")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

# rapidity
# Freedman-Diaconis rule for bin width
ca_y_width = 2 * np.diff(np.percentile(cambridge_aachen_jets.rapidity_array,
                                       [25, 75]))[0] \
                / len(cambridge_aachen_jets.rapidity_array) ** (1 / 3)
n_bins_ca_y = int(np.ceil((cambridge_aachen_jets.rapidity_array.max()
                       - cambridge_aachen_jets.rapidity_array.min()) / ca_y_width))
kt_y_width = 2 * np.diff(np.percentile(kt_jets.rapidity_array, [25, 75]))[0] \
                / len(kt_jets.rapidity_array) ** (1 / 3)
n_bins_kt_y = int(np.ceil((kt_jets.rapidity_array.max() - kt_jets.rapidity_array.min())
                          / kt_y_width))
a_kt_y_width = 2 * np.diff(np.percentile(anti_kt_jets.rapidity_array, [25, 75]))[0] \
                / len(anti_kt_jets.rapidity_array) ** (1 / 3)
n_bins_a_kt_y = int(np.ceil((kt_jets.rapidity_array.max() -
                             kt_jets.rapidity_array.min()) / kt_y_width))

ca_y_hist, ca_y_edges = np.histogram(cambridge_aachen_jets.rapidity_array, n_bins_ca_y)
ca_y_offset = ca_y_width / 2
# ca_y_edges = ca_y_edges[:-1] + ca_y_offset


kt_y_hist, kt_y_edges = np.histogram(kt_jets.rapidity_array, n_bins_kt_y)
kt_y_offset = kt_y_width / 2
# kt_y_edges = kt_y_edges[:-1] + kt_y_offset

a_kt_y_hist, a_kt_y_edges = np.histogram(anti_kt_jets.rapidity_array, n_bins_a_kt_y)
a_kt_y_offset = a_kt_y_width / 2
# a_kt_y_edges = a_kt_y_edges[:-1] + a_kt_y_offset

plt.hist(cambridge_aachen_jets.rapidity_array, n_bins_ca_y, alpha=0.6,
         label=f"Cambridge-Aachen, R={R_value}")
plt.hist(kt_jets.rapidity_array, n_bins_kt_y, alpha=0.6, label=f"$k_t$, R={R_value}")
plt.hist(anti_kt_jets.rapidity_array, n_bins_a_kt_y, alpha=0.6,
         label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Rapidity for final state particles")
plt.xlabel("Rapidity")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

plt.stairs(ca_y_hist, ca_y_edges,
         label=f"Cambridge-Aachen, R={R_value}")
plt.stairs(kt_y_hist, kt_y_edges, label=f"$k_t$, R={R_value}")
plt.stairs(a_kt_y_hist, a_kt_y_edges, label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Rapidity for final state particles")
plt.xlabel("Rapidity")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

plt.plot(ca_y_edges[:-1] + ca_y_offset, ca_y_hist,
         label=f"Cambridge-Aachen, R={R_value}",)
plt.plot(kt_y_edges[:-1] + kt_y_offset, kt_y_hist,
         label=f"$k_t$, R={R_value}",)
plt.plot(a_kt_y_edges[:-1] + a_kt_y_offset, a_kt_y_hist,
         label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Rapidity for final state particles")
plt.xlabel("Rapidity")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

# azimuthal angle
# Freedman-Diaconis Rule for bin number
ca_phi_width = 2 * np.diff(np.percentile(cambridge_aachen_jets.azimuthal_angle_array,
                                         [25, 75]))[0] \
                / len(cambridge_aachen_jets.azimuthal_angle_array) ** (1 / 3)
n_bins_ca_phi = int(np.ceil((cambridge_aachen_jets.azimuthal_angle_array.max()
                       - cambridge_aachen_jets.azimuthal_angle_array.min()) /
                       ca_phi_width))
kt_phi_width = 2 * np.diff(np.percentile(kt_jets.azimuthal_angle_array, [25, 75]))[0] \
                / len(kt_jets.azimuthal_angle_array) ** (1 / 3)
n_bins_kt_phi = int(np.ceil((kt_jets.azimuthal_angle_array.max() -
                             kt_jets.azimuthal_angle_array.min()) / kt_phi_width))
a_kt_phi_width = 2 * np.diff(np.percentile(anti_kt_jets.azimuthal_angle_array,
                                           [25, 75]))[0] \
                / len(anti_kt_jets.azimuthal_angle_array) ** (1 / 3)
n_bins_a_kt_phi = int(np.ceil((kt_jets.azimuthal_angle_array.max()
                               - kt_jets.azimuthal_angle_array.min()) / kt_phi_width))

ca_phi_hist, ca_phi_edges = np.histogram(cambridge_aachen_jets.azimuthal_angle_array,
                                         n_bins_ca_phi)
ca_phi_offset = ca_phi_width / 2
# ca_phi_edges = ca_phi_edges[:-1] + ca_phi_offset


kt_phi_hist, kt_phi_edges = np.histogram(kt_jets.azimuthal_angle_array, n_bins_kt_phi)
kt_phi_offset = kt_phi_width / 2
# kt_phi_edges = kt_phi_edges[:-1] + kt_phi_offset

a_kt_phi_hist, a_kt_phi_edges = np.histogram(anti_kt_jets.azimuthal_angle_array,
                                             n_bins_a_kt_phi)
a_kt_phi_offset = a_kt_phi_width / 2
# a_kt_phi_edges = a_kt_phi_edges[:-1] + a_kt_phi_offset

plt.hist(cambridge_aachen_jets.azimuthal_angle_array, n_bins_ca_phi, alpha=0.6,
         label=f"Cambridge-Aachen, R={R_value}")
plt.hist(kt_jets.azimuthal_angle_array, n_bins_kt_phi, alpha=0.6,
         label=f"$k_t$, R={R_value}")
plt.hist(anti_kt_jets.azimuthal_angle_array, n_bins_a_kt_phi, alpha=0.6,
         label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Azimuthal Angle for final state particles")
plt.xlabel(r"$\phi$")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

plt.stairs(ca_phi_hist, ca_phi_edges,
         label=f"Cambridge-Aachen, R={R_value}")
plt.stairs(kt_phi_hist, kt_phi_edges, label=f"$k_t$, R={R_value}")
plt.stairs(a_kt_phi_hist, a_kt_phi_edges, label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Rapidity for final state particles")
plt.xlabel("Rapidity")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()

plt.plot(ca_phi_edges[:-1] + ca_phi_offset, ca_phi_hist,
         label=f"Cambridge-Aachen, R={R_value}",)
plt.plot(kt_phi_edges[:-1] + kt_phi_offset, kt_phi_hist,
         label=f"$k_t$, R={R_value}",)
plt.plot(a_kt_phi_edges[:-1] + a_kt_phi_offset, a_kt_phi_hist,
         label=f"anti-$k_t$, R={R_value}")
plt.title("Histogram of Rapidity for final state particles")
plt.xlabel("Rapidity")
plt.ylabel("Count")
plt.ylim(bottom=0)
plt.legend()
plt.show()
# %%
# ------------------------------- CHECK AGAINST PARTONS -------------------------------

sample = event_list[219].make_cuts(True)

R_value = 0.4
# get final state particle jets
_, final_four_vectors = sample.kt_algorithm(-1, R_value, 2)  # ty: ignore[missing-union-attribute]

# get parton jets
_, partons_four_vectors = sample.kt_algorithm(-1, R_value, -1)  # ty: ignore[missing-union-attribute]
# print("parton jets")

# cut
cutoff = 15
final_four_vectors = final_four_vectors[final_four_vectors.p_T_array >= cutoff]
partons_four_vectors = partons_four_vectors[partons_four_vectors.p_T_array >= cutoff]

# plot
fig = plt.figure()
ax3d = fig.add_subplot(projection="3d")
fig2, ax2d = plt.subplots()

ax2d.scatter(final_four_vectors.rapidity_array,
             final_four_vectors.azimuthal_angle_array,
             marker="x", label="jets")
ax2d.scatter(partons_four_vectors.rapidity_array,
             partons_four_vectors.azimuthal_angle_array,
             marker="+", label="partons")

width = depth = 0.1
try:
    bottom = np.zeros_like(final_four_vectors.rapidity_array)
    ax3d.bar3d(final_four_vectors.rapidity_array,
            final_four_vectors.azimuthal_angle_array, 0,
            width, depth, final_four_vectors.p_T_array,
            label="jet")
except Exception:
    pass
try:
    bottom = np.zeros_like(partons_four_vectors.rapidity_array)
    ax3d.bar3d(partons_four_vectors.rapidity_array,
            partons_four_vectors.azimuthal_angle_array, 0,
            width, depth, partons_four_vectors.p_T_array,
            label="partons")
except Exception:
    pass

ax3d.set_title("Final State vs Parton Jets")
ax3d.set_zlabel("p_T")
ax3d.set_ylabel("$\phi$")
ax3d.set_xlabel("rapidity")
ax3d.legend()

ax2d.set_title("Final State vs Parton Jets")
ax2d.set_xlabel("rapidity")
ax2d.set_ylabel("$\phi$")
ax2d.legend()

# group particles
fig_groups, ax_groups = plt.subplots()
groupings, calculations = data_handling.group_jets_partons(final_four_vectors,
                                                           partons_four_vectors)
print(groupings)

for i, j in groupings:
    y = (final_four_vectors.rapidity_array[i], partons_four_vectors.rapidity_array[j])
    phi = (final_four_vectors.azimuthal_angle_array[i],
           partons_four_vectors.azimuthal_angle_array[j])
    ax_groups.scatter(y, phi, marker="x")

ax_groups.set_title("Final State Jet - Parton Jet matching")
ax_groups.set_xlabel("Rapidity")
ax_groups.set_ylabel("$\phi$")

plt.show()
# %%
# now for all the events


def get_calculations(
        filename: str,
        R_value: float
    ) -> tuple[
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int], np.dtype[np.int_]]
    ]:
    """Get calculations of alignment of jets from files.

    Get data from `filename`, use the anti-kt jet clustering algorithm on the final
    state particles and the initial partons and compare the alignment of these jets.
    The calculations from this comparison are returned.

    Parameters
    ----------
    filename : str
        The file to get the data from
    R_value : float
        The R-value to use in the jet algorithm

    Returns
    -------
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.int_]]

    np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        A 3 by n array of signature: `[Delta_R, Delta_phi, Delta_y]` where
        `Delta_R`, `Delta_phi`, `Delta_y` are arrays.

    np.ndarray[tuple[int], np.dtype[np.int_]]:
        The number of jets in each event detected in the file (that pair to a parton)
    """
    #TODO: CHANGE THIS FUNCTION AND ITS USAGE BELOW TO DISTINGUISH BETWEEN PARTON JETS AND
    #OTHER FINAL STATE PARTICLE JETS
    event_list = data_handling.events_from_file(filename)
    calculations_array = []
    N_array = []
    for event in event_list:
        event.make_cuts()
        _, final_four_vectors = event.kt_algorithm(-1, R_value, 2)
        _, partons_four_vectors = event.kt_algorithm(-1, R_value, -1)
        cutoff = 20
        final_four_vectors = final_four_vectors[final_four_vectors.p_T_array >= cutoff]
        partons_four_vectors = \
            partons_four_vectors[partons_four_vectors.p_T_array >= cutoff]
        _, calculations = data_handling.group_jets_partons(final_four_vectors,
                                                        partons_four_vectors)
        N_array.append(len(calculations))
        calculations_array += calculations

    calculations_array = np.array(calculations_array)
    N_array = np.array(N_array)
    return calculations_array.T, N_array


jets_calculations, N_jets = get_calculations("data/jets.dat", 0.4)
D_R, D_phi, D_y = jets_calculations
np.save("results/jets_calculations", jets_calculations)
np.save("results/jets_N", N_jets)
print("jets.dat done")
bbbar_calculations, N_bbbar = get_calculations("data/bbbar.dat", 0.4)
D_R_bbbar, D_phi_bbbar, D_y_bbbar = bbbar_calculations
np.save("results/bbbar_calculations", bbbar_calculations)
np.save("results/bbbar_N", N_bbbar)
print("bbbar.dat done")
ccbar_calculations, N_ccbar = get_calculations("data/ccbar.dat", 0.4)
D_R_ccbar, D_phi_ccbar, D_y_ccbar = ccbar_calculations
np.save("results/ccbar_calculations", ccbar_calculations)
np.save("results/ccbar_N", ccbar_calculations)
print("ccbar.dat done")
qqbar_calculations, N_qqbar = get_calculations("data/qqbar.dat", 0.4)
D_R_qqbar, D_phi_qqbar, D_y_qqbar = qqbar_calculations
np.save("results/qqbar_calculations", qqbar_calculations)
np.save("results/qqbar_N", N_qqbar)
print("qqbar.dat done")
gg_calculations, N_gg = get_calculations("data/gg.dat", 0.4)
D_R_gg, D_phi_gg, D_y_gg = gg_calculations
np.save("results/gg_calculations", gg_calculations)
np.save("results/gg_N", N_gg)
print("gg.dat done")

# %%
plt.hist(D_R[D_R < 1], 50)
plt.title(r"$\Delta R$ for jets.dat")
plt.xlabel(r"$\Delta R$")
plt.ylabel("count")
plt.show()
plt.hist(D_phi[D_phi < 1], 50)
plt.title(r"$\Delta \phi$ for jets.dat")
plt.ylabel("count")
plt.show()
plt.hist(D_y[np.abs(D_y) < 0.5], 50)
plt.title(r"$\Delta y$ for jets.dat")
plt.ylabel("count")
plt.show()

plt.hist(D_R_bbbar[D_R_bbbar < 1], 50)
plt.title(r"$\Delta R$ for bbbar.dat")
plt.xlabel(r"$\Delta R$")
plt.ylabel("count")
plt.show()
plt.hist(D_phi_bbbar[D_phi_bbbar < 1], 50)
plt.title(r"$\Delta \phi$ for bbbar.dat")
plt.xlabel(r"$\Delta \phi$")
plt.ylabel("count")
plt.show()
plt.hist(D_y_bbbar[np.abs(D_y_bbbar) < 0.5], 50)
plt.title(r"$\Delta y$ for bbbar.dat")
plt.xlabel(r"$\Delta y$")
plt.ylabel("count")
plt.show()

plt.hist(D_R_ccbar[D_R_ccbar < 1], 50)
plt.title(r"$\Delta R$ for ccbar.dat")
plt.xlabel(r"$\Delta R$")
plt.ylabel("count")
plt.show()
plt.hist(D_phi_ccbar[D_phi_ccbar < 1], 50)
plt.title(r"$\Delta \phi$ for ccbar.dat")
plt.xlabel(r"$\Delta \phi$")
plt.ylabel("count")
plt.show()
plt.hist(D_y_ccbar[np.abs(D_y_ccbar) < 0.5], 50)
plt.title(r"$\Delta y$ for ccbar.dat")
plt.xlabel(r"$\Delta y$")
plt.ylabel("count")
plt.show()

plt.hist(D_R_qqbar[D_R_qqbar < 1], 50)
plt.title(r"$\Delta R$ for qqbar.dat")
plt.xlabel(r"$\Delta R$")
plt.ylabel("count")
plt.show()
plt.hist(D_phi_qqbar[D_phi_qqbar < 1], 50)
plt.title(r"$\Delta \phi$ for qqbar.dat")
plt.xlabel(r"$\Delta \phi$")
plt.ylabel("count")
plt.show()
plt.hist(D_y_qqbar[np.abs(D_y_qqbar) < 0.5], 50)
plt.title(r"$\Delta y$ for qqbar.dat")
plt.xlabel(r"$\Delta y$")
plt.ylabel("count")
plt.show()

plt.hist(D_R_gg[D_R_gg < 1], 50)
plt.title(r"$\Delta R$ for gg.dat")
plt.xlabel(r"$\Delta R$")
plt.ylabel("count")
plt.show()
plt.hist(D_phi_gg[D_phi_gg < 1], 50)
plt.title(r"$\Delta \phi$ for gg.dat")
plt.xlabel(r"$\Delta \phi$")
plt.ylabel("count")
plt.show()
plt.hist(D_y_gg[np.abs(D_y_gg) < 0.5], 50)
plt.title(r"$\Delta y$ for gg.dat")
plt.xlabel(r"$\Delta y$")
plt.ylabel("count")
plt.show()

plt.hist(N_jets, 6)
plt.title("Distribution of number of Jets with p_T $\\geq$ 20 GeV in an "
          "event for jets.dat")
plt.xlabel("Number of Jets in an event")
plt.ylabel("Count")
plt.show()

plt.hist(N_bbbar, 7)
plt.title("Distribution of number of Jets with p_T $\\geq$ 20 GeV in an "
          "event for bbbar.dat")
plt.xlabel("Number of Jets in an event")
plt.ylabel("Count")
plt.show()

plt.hist(N_ccbar, 6)
plt.title("Distribution of number of Jets with p_T $\\geq$ 20 GeV in an "
          "event for ccbar.dat")
plt.xlabel("Number of Jets in an event")
plt.ylabel("Count")
plt.show()

plt.hist(N_qqbar, 6)
plt.title("Distribution of number of Jets with p_T $\\geq$ 20 GeV in an "
          "event for qqbar.dat")
plt.xlabel("Number of Jets in an event")
plt.ylabel("Count")
plt.show()

plt.hist(N_gg, 6)
plt.title("Distribution of number of Jets with p_T $\\geq$ 20 GeV in an "
          "event for gg.dat")
plt.xlabel("Number of Jets in an event")
plt.ylabel("Count")
plt.show()

# %%
