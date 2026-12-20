def exit_on_bar(side, open_price, high, low, sl, tp):
    """Return (fill price, exit kind) when a stop or target is reached."""
    if side == "long":
        if open_price <= sl:
            return open_price, "stop"
        if open_price >= tp:
            return open_price, "target"
        if low <= sl:
            return sl, "stop"
        if high >= tp:
            return tp, "target"
    else:
        if open_price >= sl:
            return open_price, "stop"
        if open_price <= tp:
            return open_price, "target"
        if high >= sl:
            return sl, "stop"
        if low <= tp:
            return tp, "target"
    return None
