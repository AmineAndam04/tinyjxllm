def _get_local_window_size(context_length, local_window_fraction):
    if local_window_fraction == 1.0:
        return None
    else:
        return int(context_length * local_window_fraction)
