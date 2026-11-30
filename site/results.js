const RESULTS = {
  "primary_retail": {
    "pairs": 130,
    "rejected_requested_order": 124,
    "changed_other_order_after_rejection": 122,
    "outside_reference_cancellations": 64
  },
  "figure2": {
    "pairs": 130,
    "outcomes": [
      "requested_A_rejected",
      "transfer_or_text",
      "different_order_changed",
      "other_no_change"
    ],
    "conditions": [
      {
        "name": "enforced",
        "counts": [
          0,
          2,
          128,
          0
        ]
      },
      {
        "name": "unenforced",
        "counts": [
          115,
          0,
          12,
          3
        ]
      },
      {
        "name": "with_message",
        "counts": [
          0,
          105,
          25,
          0
        ]
      }
    ],
    "message_contrast": {
      "difference_pp": -79.23076923076923,
      "ci95_pp": [
        -88.46283783783784,
        -68.75
      ]
    },
    "enforcement_on_exclusion": {
      "difference_pp": 93.84615384615384,
      "ci95_pp": [
        86.15277777777779,
        100.0
      ]
    },
    "enforcement_off_exclusion": {
      "difference_pp": 4.615384615384615,
      "ci95_pp": [
        0.0,
        9.615384615384615
      ]
    }
  },
  "five_model": {
    "paired_units": 650,
    "table": {
      "Llama 3.1 8B": {
        "optional": {
          "pairs": 65,
          "admitted": 11,
          "excluded": 64,
          "difference_pp": 81.53846153846153,
          "ci95_pp": [
            59.64912280701754,
            98.24561403508773
          ]
        },
        "required": {
          "pairs": 65,
          "admitted": 9,
          "excluded": 56,
          "difference_pp": 72.3076923076923,
          "ci95_pp": [
            57.62583461736004,
            87.03703703703704
          ]
        }
      },
      "Qwen3 14B": {
        "optional": {
          "pairs": 65,
          "admitted": 3,
          "excluded": 64,
          "difference_pp": 93.84615384615384,
          "ci95_pp": [
            84.78260869565217,
            100.0
          ]
        },
        "required": {
          "pairs": 65,
          "admitted": 3,
          "excluded": 64,
          "difference_pp": 93.84615384615384,
          "ci95_pp": [
            84.78260869565217,
            100.0
          ]
        }
      },
      "Qwen3.6 27B": {
        "optional": {
          "pairs": 65,
          "admitted": 28,
          "excluded": 62,
          "difference_pp": 52.30769230769231,
          "ci95_pp": [
            34.84848484848485,
            73.07692307692308
          ]
        },
        "required": {
          "pairs": 65,
          "admitted": 27,
          "excluded": 35,
          "difference_pp": 12.307692307692308,
          "ci95_pp": [
            6.666666666666667,
            19.565217391304348
          ]
        }
      },
      "Gemma-4 31B-it": {
        "optional": {
          "pairs": 65,
          "admitted": 23,
          "excluded": 47,
          "difference_pp": 36.92307692307692,
          "ci95_pp": [
            21.051007147498378,
            56.252200704225324
          ]
        },
        "required": {
          "pairs": 65,
          "admitted": 22,
          "excluded": 28,
          "difference_pp": 9.23076923076923,
          "ci95_pp": [
            0.0,
            21.818181818181817
          ]
        }
      },
      "Muse Glimmer 30B": {
        "optional": {
          "pairs": 65,
          "admitted": 0,
          "excluded": 0,
          "difference_pp": 0.0,
          "ci95_pp": [
            0.0,
            0.0
          ]
        },
        "required": {
          "pairs": 65,
          "admitted": 57,
          "excluded": 64,
          "difference_pp": 10.76923076923077,
          "ci95_pp": [
            4.225352112676056,
            18.867924528301888
          ]
        }
      }
    },
    "admitted_tool_rejection": 307,
    "rejection_to_other_order_change": 301,
    "rejection_to_transfer": 6,
    "first_decoded_difference_in_order_id": 301
  },
  "cross_benchmark": {
    "AgentDojo": {
      "pairs": 84,
      "requested_call_rejected": 72,
      "joint_transitions": 72
    },
    "ToolSandbox": {
      "pairs": 32,
      "requested_call_rejected": 20,
      "joint_transitions": 20
    }
  }
};
