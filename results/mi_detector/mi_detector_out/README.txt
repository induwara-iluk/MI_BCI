MI-vs-rest detector (EEG-TCNet), channel set K1 ['C3', 'Cz', 'C4', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4']
Window 4.0 s, decision every 0.1 s, causal band-pass (4.0, 40.0) Hz, EA=True, seeds [42, 43, 44].
models/bundle_K1_A0x.pt : everything needed for inference (weights of all seeds, R_T, config)
models/tcnet_*_seed*.pt            : raw state_dicts;  pretrained/ : cross-subject pretrained weights
timelines/timeline_*_A0xE.csv.gz   : P(MI) every 0.1 s for the whole E session (p_none, p_calib, p_online) + labels
   t_run = end of the 4 s window (s from run start); y_soft = MI fraction of the window; gt_now = label at t_run;
   trial / t_in_trial / cls (0 L, 1 R, 2 F, 3 T) / artifact for MI runs; kind = eog | mi
metrics_per_subject.csv, metrics_summary.csv, tests_vs_none.csv, train_info.csv, train_history.csv, figures/

Local use:
    import mi_detector_lib as L
    det = L.StreamingDetector(L.load_bundle("models/bundle_K1_A01.pt"), adapt="online")
    det.new_run()
    for block in eeg_blocks:            # (22, m) or (8, m) raw EEG in uV at 250 Hz
        for t_end, p_mi in det.push(block): ...
