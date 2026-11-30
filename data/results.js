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
  }
};
