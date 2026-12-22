"""Player-prop markets: which ESPN bet types map to which model stats."""

BASE_STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk"]

# market key -> the base stats it sums
MARKETS: dict[str, tuple[str, ...]] = {
    "pts": ("pts",),
    "reb": ("reb",),
    "ast": ("ast",),
    "fg3m": ("fg3m",),
    "stl": ("stl",),
    "blk": ("blk",),
    "pts_reb": ("pts", "reb"),
    "pts_ast": ("pts", "ast"),
    "ast_reb": ("ast", "reb"),
    "pra": ("pts", "reb", "ast"),
}

# ESPN prop-bet type.name -> market key (everything else is ignored)
ESPN_MARKETS: dict[str, str] = {
    "Total Points": "pts",
    "Total Rebounds": "reb",
    "Total Assists": "ast",
    "Total 3-Point Field Goals": "fg3m",
    "Total Steals": "stl",
    "Total Blocks": "blk",
    "Total Points and Rebounds": "pts_reb",
    "Total Points and Assists": "pts_ast",
    "Total Assists and Rebounds": "ast_reb",
    "Total Points, Rebounds, and Assists": "pra",
}
