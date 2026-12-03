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
clustered_four_vectors = clustered_four_vectors[clustered_four_vectors.p_T_array > 20]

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
