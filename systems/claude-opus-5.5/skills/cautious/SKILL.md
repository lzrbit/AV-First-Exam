# cautious
`drive` with a speed cap: each 0.5 s segment of DrivoR's progress profile is limited to `speed_cm_s`/100 * 0.5 m (default 400 cm/s). DrivoR stops are still respected (the cap never exceeds DrivoR's progress). In HUGSIM the decision stays in force after its duration until the next dispatcher decision.
