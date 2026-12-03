import pygenn
import time
import numpy 

BIMODAL_LIF = pygenn.create_neuron_model(
    "class_name" = "bimodalLIF",
    "params"     = ["C", "TauM", "Vrest", "Vreset", "Vthresh", "Ioffset", "TauRefrac"],
    "vars"       = [
        ("V", "scalar"),
        ("RefracTime", "scalar")
    ],
    "derived_params" = [
        ("ExpTC", lambda pars, dt : numpy.exp(-dt / pars["TauM"])),
        ("Rmembrane", lambda pars, dt : pars["TauM"] / pars["C"])
    ],
    additional_input_vars = [
        ("IsynVisual", "scalar", 0.0),
        ("IsynSomatosensory", "scalar", 0.0)
    ],
    sim_code = """
    if (RefracTime <= 0.0) {
        const scalar alpha = ((Isyn + IsynVisual + IsynSomatosensory + Ioffset) * Rmembrane) + Vrest:
        V = alpha - (ExpTC * (alpha - V));
    } else {
        RefracTime -= dt;
    }
    """,
    threshold_condition_code = "RefracTime <= 0.0 && V >= Vthresh",
    reset_code = """
    V = Vreset;
    RefracTime = TauRefrac;
    """
)

MEMORY_NEURON = pygenn.create_neuron_model(
    class_name = "MemoryNeuron",
    params     = ["TauM", "Vrest", "Vreset", "Vthresh", "TauRefrac"],
    vars       = [
        ("V", "scalar"),
        ("RefracTime", "scalar"),
        ("LatchGate", "scalar")
    ],
    additional_input_vars = [
        ("LatchIn", "scalar", 0.0)
    ],
    sim_code = """
        if (RefracTime <= 0.0) {
            V += ((-V - Vrest) + Isyn + LatchGate * LatchIn) / TauM) * dt;
        } else {
            RefracTime -= dt;
        }
    """
)