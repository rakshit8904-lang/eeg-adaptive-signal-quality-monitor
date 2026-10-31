"""Research-informed SIR label mapping adapted from Grosselin et al. (2019)."""

def label_sir(sir_db, good_db=10.0, moderate_db=0.0):
    """Map controlled SIR to GOOD/MODERATE/POOR using adapted SNR bands.

    GOOD: SIR >= 10 dB; MODERATE: 0 <= SIR < 10 dB;
    POOR: SIR < 0 dB. The source paper reports these bands for SNR;
    this project applies the same dB boundaries to SIR because its
    controlled contaminant is additive interference.
    """
    if sir_db >= good_db:
        return 'GOOD'
    if sir_db >= moderate_db:
        return 'MODERATE'
    return 'POOR'
