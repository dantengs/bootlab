"""Opt-in experiment names are hyphen-separated, with explicit switches."""


flags = 'reuse keep by btx sum max verify profile qnorm qfuse qrec qloop qcols qinv br bp assembly sf sd pf shared overlap rhs mixed capture lshare pcopy bcols xychol qstream duplicates tileout roundout bases projected xfactors xinverse srow qrows qshort qwide qwindow'.split()


# A site pins the entire set of switches. Other modes keep all new
# features off, even if the launcher inherited tuning variables.
DEFAULTS = dict.fromkeys(flags, 0)
DEFAULTS.update(qt=1, qc=16, sc=16, guard=0, skip=0, lift=0, ridge=0)
NEXT = (
    'opt-reuse-keep-by-btx-bp-sum-max-qnorm-qfuse-qrec-qloop-qt3-assembly-sf-pf'
    '-shared-overlap-lshare-pcopy-xychol-qstream-duplicates-tileout-roundout'
    '-bases-projected-xinverse'
)


def configure(arm, env, solver=None, dynamic=None, state=None):
    if not (arm.startswith('opt') or arm=='prevxy'):
        return
    config = arm.split('-')[1:]
    for flag, default in DEFAULTS.items():
        env['BOOTLAB_OPT_'+flag.upper()]=str(1 if flag in config else default)
    env['BOOTLAB_STAGE_TIMING']=str(int('plain' not in config))
    for part in config:
        if part.startswith('lift') and part[4:].isdigit():
            env['BOOTLAB_OPT_LIFT']=part[4:]
            continue
        if part.startswith('ridge') and part[5:].isdigit():
            env['BOOTLAB_OPT_RIDGE']=part[5:]
            continue
        if part.startswith('guard') and part[5:].isdigit():
            env['BOOTLAB_OPT_GUARD']=part[5:]
            continue
        if part.startswith('skip') and part[4:].isdigit():
            env['BOOTLAB_OPT_SKIP']=part[4:]
            continue
        if part[:2] in ('qt','qc','sc') and part[2:].isdigit():
            env['BOOTLAB_OPT_'+part[:2].upper()]=part[2:]
            continue
        if part=='qcheck':
            env['BOOTLAB_SCHUR_VERIFY']='1'
            continue
        if part in flags or part=='plain':
            continue
        raise ValueError(part)


def site_switches(mode):
    env = {}
    arm = {"next": NEXT, "wide": NEXT + "-qwide", "window": NEXT + "-qwide-qwindow"}
    configure(arm.get(mode, "opt"), env)
    del env["BOOTLAB_STAGE_TIMING"]
    return env
