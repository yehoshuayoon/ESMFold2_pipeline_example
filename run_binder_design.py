import json
import pickle
from pathlib import Path

import modal
import pandas as pd


# ============================================================================
# TARGET PROTEIN(S)  --  edit here.  1 chain (e.g. EGFR) or 2 chains (e.g. avb3)
# Sequences are exact UniProt subsequences (verified). Chains are joined with
# "|" when passed to ESMFold2; the modified binder_design.py supports 1-2 chains.
# ============================================================================

# EGFR ectodomain (UniProt P00533, mature res 1-621 = precursor 25-645; domains I-IV)
EGFR_ECD = (
    "LEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQE"
    "VAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEIL"
    "HGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGE"
    "ENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATCKDTC"
    "PPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVR"
    "KCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHT"
    "PPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLN"
    "ITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQ"
    "VCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQCHPECLP"
    "QAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNC"
    "TYGCTGPGLEGCPTNGPKIPS"
)  # length = 621

# Integrin alpha-V headpiece (UniProt P06756, mature res 1-600; beta-propeller + thigh)
ITGAV_HEADPIECE = (
    "FNLDVDSPAEYSGPEGSYFGFAVDFFVPSASSRMFLLVGAPKANTTQPGIVEGGQVLKCD"
    "WSSTRRCQPIEFDATGNRDYAKDDPLEFKSHQWFGASVRSKQDKILACAPLYHWRTEMKQ"
    "EREPVGTCFLQDGTKTVEYAPCRSQDIDADGQGFCQGGFSIDFTKADRVLLGGPGSFYWQ"
    "GQLISDQVAEIVSKYDPNVYSIKYNNQLATRTAQAIFDDSYLGYSVAVGDFNGDGIDDFV"
    "SGVPRAARTLGMVYIYDGKNMSSLYNFTGEQMAAYFGFSVAATDINGDDYADVFIGAPLF"
    "MDRGSDGKLQEVGQVSVSLQRASGDFQTTKLNGFEVFARFGSAIAPLGDLDQDGFNDIAI"
    "AAPYGGEDKKGIVYIFNGRSTGLNAVPSQILEGQWAARSMPPSFGYSMKGATDIDKNGYP"
    "DLIVGAFGVDRAILYRARPVITVNAGLEVYPSILNQDNKTCSLPGTALKVSCFNVRFCLK"
    "ADGKGVLPRKLNFQVELLLDKLKQKGAIRRALFLYSRSPSHSKNMTISRGGLMQCEELIA"
    "YLRDESEFRDKLTPITIFMEYRLDYRTAADTTGLQPILNQFTPANISRQAHILLDCGEDN"
)  # length = 600

# Integrin beta-3 headpiece (UniProt P05106, mature res 1-472; PSI + hybrid + betaI)
ITGB3_HEADPIECE = (
    "GPNICTTRGVSSCQQCLAVSPMCAWCSDEALPLGSPRCDLKENLLKDNCAPESIEFPVSE"
    "ARVLEDRPLSDKGSGDSSQVTQVSPQRIALRLRPDDSKNFSIQVRQVEDYPVDIYYLMDL"
    "SYSMKDDLWSIQNLGTKLATQMRKLTSNLRIGFGAFVDKPVSPYMYISPPEALENPCYDM"
    "KTTCLPMFGYKHVLTLTDQVTRFNEEVKKQSVSRNRDAPEGGFDAIMQATVCDEKIGWRN"
    "DASHLLVFTTDAKTHIALDGRLAGIVQPNDGQCHVGSDNHYSASTTMDYPSLGLMTEKLS"
    "QKNINLIFAVTENVVNLYQNYSELIPGTTVGVLSMDSSNVLQLIVDAYGKIRSKVELEVR"
    "DLPEELSLSFNATCLNNEVIPGLKSCMGLKIGDTVSFSIEAKVRGCPQEKEKSFTIKPVG"
    "FKDSLIVQVTFDCDCACQAQAEPNSHRCNNGNGTFECGVCRCGPGWLGSQCE"
)  # length = 472


# ----------------------------------------------------------------------------
# CANDIDATE DEFINITIONS
#   - "chains": list of 1 or 2 target chain sequences (order = chain A, B, ...)
#   - "hotspots": dict {chain_index (0-based) : [residue numbers, 1-based]}
#         residue numbers are positions WITHIN that chain's sequence above.
#         These are the epitope residues the binder is steered toward.
#   NOTE: residue numbering here == mature numbering of the embedded sequence
#         (EGFR mature res N -> position N; aV/b3 headpiece mature res N -> position N).
# ----------------------------------------------------------------------------

CANDIDATES = {
    # ---- #3 : EGFR + (design a binder vs GE11 epitope region) -- 1 target chain ----
    "egfr": {
        "chains": [EGFR_ECD],
        # Hotspot = cetuximab / ligand-blocking patch on domain III (mature numbering).
        # EGF binds sandwiched between domains I and III; the cetuximab epitope that
        # blocks ligand binding is confined to residues 460-480 of domain III.
        # GE11's own epitope is NOT structurally mapped, so we default to this
        # functional ligand-binding patch. (Refine if you map GE11 directly.)
        "hotspots": {0: [460, 464, 468, 472, 476, 480]},
        "is_antibody": False,
    },
    # ---- #4 : integrin avb3 + (design a binder vs the RGD pocket) -- 2 target chains ----
    "avb3": {
        "chains": [ITGAV_HEADPIECE, ITGB3_HEADPIECE],   # chain 0 = aV, chain 1 = b3
        # Hotspot = RGD-binding pocket from PDB 1L5G (Xiong et al., Science 2002).
        #   aV (chain 0): Asp150, Asp218 -> bind the RGD Arg guanidinium (Arg pocket)
        #   b3 (chain 1): Ser121, Tyr122, Ser123 (MIDAS face), Arg214, Asn215
        #                 (contact the RGD Asp), Glu220 (MIDAS metal coordination)
        # Numbering = mature (matches the embedded headpiece sequences; all in range).
        "hotspots": {0: [150, 218], 1: [121, 122, 123, 214, 215, 220]},
        "is_antibody": False,
    },
}

# >>> choose which candidate to design against <<<
ACTIVE_CANDIDATE = "egfr"      # "egfr"  (1 chain)  or  "avb3"  (2 chains)


# ============================================================================
# Design parameters
# ============================================================================

BINDER_LENGTH = 20             # <= 20 aa peptide minibinder
N_SEEDS = 2
BATCH_SIZE = 1

task_name = "2026-06J-09"
OUTPUT_DIR = Path(f"results_binder_design/{task_name}_{ACTIVE_CANDIDATE}")


def build_target_and_hotspots(candidate: dict):
    """Join chains with '|' and convert per-chain 1-based hotspot residues
    into 0-based indices over the concatenated target sequence."""
    chains = candidate["chains"]
    target_sequence = "|".join(chains)

    # offset of each chain in the concatenated (separator-free) target
    offsets, acc = [], 0
    for ch in chains:
        offsets.append(acc)
        acc += len(ch)

    hotspot_indices = []
    for chain_idx, residues in candidate.get("hotspots", {}).items():
        for r in residues:
            assert 1 <= r <= len(chains[chain_idx]), (
                f"hotspot residue {r} out of range for chain {chain_idx} "
                f"(len {len(chains[chain_idx])})"
            )
            hotspot_indices.append(offsets[chain_idx] + (r - 1))
    hotspot_indices = sorted(set(hotspot_indices))
    return target_sequence, hotspot_indices


def save_fasta(records, output_path):
    with open(output_path, "w") as f:
        for record in records:
            f.write(f">{record['binder_id']}\n")
            f.write(record["binder_sequence"] + "\n")


def save_json_safe(obj, output_path):
    try:
        with open(output_path, "w") as f:
            json.dump(obj, f, indent=2, default=str)
    except TypeError:
        with open(output_path, "w") as f:
            f.write(str(obj))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    candidate = CANDIDATES[ACTIVE_CANDIDATE]
    target_sequence, hotspot_indices = build_target_and_hotspots(candidate)

    n_chains = target_sequence.count("|") + 1
    print(f"Candidate         : {ACTIVE_CANDIDATE}")
    print(f"Target chains     : {n_chains}  (lengths {[len(c) for c in candidate['chains']]})")
    print(f"Total target len  : {len(target_sequence.replace('|',''))}")
    print(f"Binder length     : {BINDER_LENGTH}")
    print(f"Hotspot indices   : {hotspot_indices}  (0-based, concatenated)")

    ESMFold2Design = modal.Cls.from_name(
        "esmfold2-design",
        "ESMFold2DesignModal",
    )

    app = ESMFold2Design(use_scaling_critics=False)

    # ------------------------------
    # Submit jobs
    # ------------------------------

    futures = []

    for seed in range(N_SEEDS):
        print(f"Submitting seed {seed}...")

        future = app.design.spawn(
            target_sequence=target_sequence,
            binder_sequence="#" * BINDER_LENGTH,
            is_antibody=candidate["is_antibody"],
            seed=seed,
            batch_size=BATCH_SIZE,
            hotspot_indices=hotspot_indices,   # <-- epitope/hotspot targeting
        )

        print(f"Dashboard URL for seed {seed}:")
        print(future.get_dashboard_url())

        futures.append((seed, future))

    # ------------------------------
    # Collect results
    # ------------------------------

    all_records = []
    all_critic_results = {}
    all_type_info = {}

    for seed, future in futures:
        print(f"\nWaiting for seed {seed}...")

        best_sequences, trajectory, critic_results = future.get()

        print(f"Seed {seed} finished.")

        seed_dir = OUTPUT_DIR / f"seed_{seed:03d}"
        seed_dir.mkdir(exist_ok=True)

        save_json_safe(critic_results, seed_dir / "critic_results.json")

        with open(seed_dir / "trajectory.pkl", "wb") as f:
            pickle.dump(trajectory, f)

        all_critic_results[f"seed_{seed}"] = critic_results

        all_type_info[f"seed_{seed}"] = {
            "best_sequences_type": str(type(best_sequences)),
            "trajectory_type": str(type(trajectory)),
            "critic_results_type": str(type(critic_results)),
            "n_best_sequences": len(best_sequences),
        }

        for i, seq in enumerate(best_sequences, start=1):
            binder_id = f"seed_{seed:03d}_binder_{i:03d}"

            all_records.append(
                {
                    "binder_id": binder_id,
                    "seed": seed,
                    "binder_index": i,
                    "binder_length": BINDER_LENGTH,
                    "candidate": ACTIVE_CANDIDATE,
                    "hotspot_indices": str(hotspot_indices),
                    "binder_sequence": str(seq),
                    "critic_results": str(critic_results),
                }
            )

    # ------------------------------
    # Save merged results
    # ------------------------------

    print("\nSaving merged results...")

    df = pd.DataFrame(all_records)

    df.to_csv(OUTPUT_DIR / "all_binders.csv", index=False)

    save_fasta(all_records, OUTPUT_DIR / "all_binders.fasta")

    save_json_safe(all_critic_results, OUTPUT_DIR / "all_critic_results.json")
    save_json_safe(all_type_info, OUTPUT_DIR / "type_info.json")

    print("\nDone.")
    print(f"Generated {len(df)} binder sequences.")
    print(f"Saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()


"""
실행순서

modal deploy binder_design.py
python run_binder_design.py
"""
