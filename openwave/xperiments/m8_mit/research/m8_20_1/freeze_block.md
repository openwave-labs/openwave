# M8.20.1: the freeze block

## The terms

- The governing text beside the driver, `m8_20_1_task_details.md`: SHA-256 `f590716603c4ba6ff80aaf2b02220f6a7b00f85fd40caf7109300e1307338fa1`.
- The governing text beside the driver, `m8_20_task_details.md`: SHA-256 `ea42bab2dedcb522bafc8b1f9cad90ac9d76acb75c4b769e149406c09b825114`.
- The go: https://github.com/openwave-labs/openwave/pull/786#issuecomment-7588736026
- `FROZEN.json` written 2026-12-10T16:20:49Z; its pin, `FROZEN_PIN`, holds `b94ba12b7fdc092caba93b08bf5cedf7ffc8f45bfba44b0252937a994de94db4`.

## The manifest

- 80 files, SHA-256 `822d910f513b9a50f0f6d4f3e4c8b1fcbfa6eaf980e9d968e46fb531a2d863ba`; `MANIFEST_PIN` holds `822d910f513b9a50f0f6d4f3e4c8b1fcbfa6eaf980e9d968e46fb531a2d863ba`.
- Among them `m8-16-1/run/seeds.py`, M8.16.1's `run/seeds.py`, which the terms' test 6 names and their list at the freeze leaves out.

| file | SHA-256 |
| --- | --- |
| `CHANGES.md` | `184e37d5fa7d9c56123d7511905a1791b3976eb597873524ce3b6e0eefc4486d` |
| `dev/dev_dry.py` | `9485c00ff08631d51ff43c8b996d5045f90d04fc3fb87e9f9a5b9f94d0d75d63` |
| `dev/dev_dry_full.py` | `25e0e53f3619499f86367573bb5c487853ad24f86b2147b32acfbaedac2c336a` |
| `dev/dev_plumbing.py` | `d6c46162dc88f26aa3f0ec1a074cb7d1deac0a248224a8ab5ab86bc89ab41adc` |
| `dev/entry26_as_run/part4/guard.py` | `891448d58db48c27563b06d46ae3f1b9d7782e7e0ce0da986ddc3deb5b875e6e` |
| `dev/entry26_as_run/part4/test_constants.py` | `a32c9358a362ddd480ebfc37d09d52f6c32e60ca9cf157065bce13d4bb014172` |
| `dev/entry26_as_run/part6/CHANGES.md` | `045d9bf7c5698e196b24c941d57a8dcd279560d17168ce5f20b79503cb8c4843` |
| `dev/entry26_as_run/part6/driver.py` | `61a4dc8803d097ac9462e5db04bb03bb1df41a68f1d673d3c51e9451ee5a1401` |
| `dev/entry26_as_run/part6/qcontrols.py` | `9c841559a34390cb02132f202a2bbda5cbb7ddce6e6171036302fca8fa3fe7fb` |
| `dev/entry26_as_run/part6/test_constants.py` | `b13e119ae94269c2468d7dd6a2c436007a995f759687614031ef9cd3713291b3` |
| `dev/entry26_as_run/part6/test_driver.py` | `c26d84cc1e02535e43aaea99403ee41ed015dd1e7234b79f9197b2e17582a206` |
| `dev/entry26_as_run/part6/test_guard.py` | `51deb6cf113c407ce9bc042afb11cb253b7f616dd4c50837aa4ffc1b7db31674` |
| `dev/entry26_as_run/part6/write_guard.py` | `70e9c236ec2e58dd24553f2329784e68acd59519b0f7be058ede818279305277` |
| `dev/entry26_as_run/part7/CHANGES.md` | `8649740f86a950ab4fb80dbcdd98421fe0437f16f96154284d74950f15aaafe3` |
| `dev/entry26_as_run/part7/development_seeds.json` | `61498db0f3a13945e102ede0a2575e8cf2bf0500f30974703d3b70428221044f` |
| `dev/entry26_as_run/part7/driver.py` | `43c232d580292452a5faa9d5938f5f10ce9e9433ece189e06d0e381f6b0558da` |
| `dev/entry26_as_run/part7/qcontrols.py` | `9356285d4645fd5a369db0934d726b8ddeba32a17478dca5aa34ff01ff5c6d56` |
| `dev/entry26_as_run/part7/test_driver.py` | `3b6bc186a53b8e9ab8c79b591c9d79fba9dfad18b894888236cc0556e17b46d2` |
| `development_seeds.json` | `aecebda35e6ec028a8ccec9b8a68ba1a2a2ca8f00c4264583312ae80e9266ce3` |
| `driver.py` | `2f56a915bae46ade5a61d73d150025390daceb74c14dacf96252391d616abcfb` |
| `dry.py` | `5ec051e77761a66c6427a78eb32f26dc00cb6eafd357559c1c9dec1bf242aa05` |
| `freeze_block.py` | `7e4a9884fcf9c62b5fde174a5040d598aa6cd7253265a8fe31689a3cc97a1070` |
| `guard.py` | `9e62a79f1c22a5225e282f34130bf2e6201b3f4e40296a34e48452ca50e5c6a9` |
| `loader.py` | `20b8f565f7220797453656ef452fb2f2477e3af41769311954c131443e003b46` |
| `m8-16-1/run/seeds.py` | `11916c7ccd9c27583933c78b8d79f5c9ed0472c4ade946312acf4cf0bd80d87c` |
| `m8-20/prototype/DESIGN.md` | `1b322193c7535d81e29cf1bf2620877d4541448d56727f12b48e0ed25dff18a3` |
| `m8-20/prototype/DEVLOG.md` | `9b7b6f898e60ee3e8377d4c7c230e67f0d62fbeff2b3d23ad15214dd5a953764` |
| `m8-20/prototype/FE.sha256` | `3f5f91471577ab46f5e7f798368bdf02a3d1d1614d6b05a9ce5c3e5b339ea78f` |
| `m8-20/prototype/INSTRUMENT.sha256` | `765dc9c1045f7da71b4c6986b9717c5245942d32fb164908510dbcc607f32ada` |
| `m8-20/prototype/README.md` | `54c62ca31d69b1dbbdf4c5361c6a9f67cd0042764551608dfc2f4373be2f6e0e` |
| `m8-20/prototype/SHA256SUMS` | `ce81cd7e60816e427494e6bc6c5577b8051a13e37c9d82be264b44ca8ba725b1` |
| `m8-20/prototype/controls.py` | `86e167e4a9a33db6eea834a3eee071f613d2a28109250d77557269f9fb54805c` |
| `m8-20/prototype/dev/dev_arms.py` | `2e53c6808f8a01d97ef4e9f87b54822f5ad1ffa8f8f1b889b8572f19ea28cb0e` |
| `m8-20/prototype/dev/dev_dmd_moduli.py` | `0a57c49ddb5f7995fc9857d7cdb0fd8d0e4b9167007d6fde8070263eae1dd382` |
| `m8-20/prototype/dev/dev_fecheck.py` | `0982cb53e3d32b8a3cd2d11f75ff1e643bbe255d07df23f30fd96c91f8cc6d5d` |
| `m8-20/prototype/dev/dev_fft_vs_dense.py` | `ea31b74878472e5ce9509b282fcb41dc367162374d37308c88052fa7ccabdaa8` |
| `m8-20/prototype/dev/dev_matched_growth.py` | `20014523bddcc2990de1921e9bfa9855372b50b3ed917dbe68fae4283b356432` |
| `m8-20/prototype/dev/dev_rule_stop.py` | `947f252bac421f5d13767a09a2312a8c0996058b6cebbdd0a3427cea79d83bbf` |
| `m8-20/prototype/dev/dev_timearm.py` | `624522623f202fd12beb9070d1657d6a360424d145a77a12254fef4291879906` |
| `m8-20/prototype/dev/dev_window_replay.py` | `72a916a2001f6c95c2a086d0a19ec96e61fa0443f192be31d01ac33071692095` |
| `m8-20/prototype/fecheck.py` | `824ed3919394211f5d438d9a017bc2e41c4c151cd5101c5be901c90e10609b6a` |
| `m8-20/prototype/fftcubic.py` | `cf31a82c65d8d2730d125d74aa2b3397e36b829ed6ae1553c1266278e3e25b93` |
| `m8-20/prototype/pin.py` | `cebb5b688e15285ca868ce2c2a08184c35a812c6a871fc70ccce11ebb1a1164d` |
| `m8-20/prototype/record/00_dry.json` | `f4cd9b2410b5ce85cbf692a702c97b13201d8c1317f23f3ae8005475accacf12` |
| `m8-20/prototype/record/01_c1.json` | `cdfbd4487adfe78127bb389fdc82da6c1a3ab59b92ad2465a53faa27a7959057` |
| `m8-20/prototype/record/02_c2.json` | `60dfaaca46d04f4cc8a8bee2d46366bf9177e7e3c5100ee692c30db67e694759` |
| `m8-20/prototype/record/03_c3.json` | `c7d2906fef896516b467e8f325dd94543938472376e24b258d30974e2c6603a2` |
| `m8-20/prototype/record/04_c4.json` | `b2d36b68f1a33929763508ec9b545062f91c6975ffb6db217eee116d35f56c60` |
| `m8-20/prototype/record/05_c5.json` | `79f0fc9ce7c2960409fcf778ec8b21509213d75b46eb5f590bd35f7796a3e314` |
| `m8-20/prototype/record/06_c6.json` | `70dacfc2d1484ff626df9c8a62ab12932f91cd64ed282aa506da8992f8877e51` |
| `m8-20/prototype/record/07_c7.json` | `e87c16ee9739ba824f45a7e108c14d8d01a5b43e6a2e1299cc91ed64d310eb67` |
| `m8-20/prototype/record/08_c8.json` | `5cc71d710c2e156c4a54c98687655b50227418de1e72aff290ac3853318f0ddb` |
| `m8-20/prototype/record/09_c9.json` | `e4a590cac6968e84e85e536e2894b163e028e66a08ff9e256f5747fdbfd8d4f9` |
| `m8-20/prototype/record/10_c10.json` | `3c2753cbde72009ef2f0199ba677069a9c6789c72fc4136726586e05916acf36` |
| `m8-20/prototype/record/11_c11.json` | `85dfc3923c7b62a098fbf36567d18dd65715c2df06cffe34fbf3da2a25912acc` |
| `m8-20/prototype/record/12_rule.json` | `a68b61931dbbf9a3380842d8d171a0ecf59aaa6c46a09304253a9e6fc42439bd` |
| `m8-20/prototype/record/SUMMARY.json` | `05ab517f88b3ba42c94349e3a32188e93e7168ca52fa7c1d429d1e1093608c4e` |
| `m8-20/prototype/record/run.log` | `79b30ca5f01b8ac13b6ab99afc30bb4e43d94d9af46af05f4a9210eb112bc3bc` |
| `m8-20/prototype/timearm.py` | `975ff084e1d12e16d47464251e0bfe840b900756f443c3ee5a24c5d6d2635015` |
| `m8-20/prototype/timing/time_cubic.py` | `d612aba2b1fbddbabfa1602f80afc04175d2226fe9d8cd9e35985b07ec5b01ae` |
| `m8-20/prototype/timing/timing_r4.out` | `5951735fc876f764488b43d13b0926ea82f4b21e215413b5a52044c02077790d` |
| `m8_20_1_task_details.md` | `f590716603c4ba6ff80aaf2b02220f6a7b00f85fd40caf7109300e1307338fa1` |
| `m8_20_task_details.md` | `ea42bab2dedcb522bafc8b1f9cad90ac9d76acb75c4b769e149406c09b825114` |
| `member.py` | `85d7d3250dfcf1658c0b94f5f938bea95f30a290003cbc5ec30d6097e685dbfc` |
| `pin_manifest.py` | `5fb9cc4cb90ea80d54010328dde400fe9515b60f68482ed53d4dcd1139e938f6` |
| `qcontrols.py` | `620288ac500dcecb6866887699468c52f62aad55739bf3a03a4ff1805e1fecad` |
| `readcore.py` | `e8f566ae3daa76787465e3ff0cac4af43e496e26f8d6c0f76af86ba9c2b0171a` |
| `score.py` | `0ff9b07e21f7a4f1a5c597c5772562b4a03997ad89177966bf377d1ecfe473c2` |
| `terms/README.md` | `f883f9166e6c1cd9d9df7012fa7de9f65b8248c5bbcb424bf7ae82875d3c5b0b` |
| `terms/SHA256SUMS` | `ed76c0a57ff8b556f0487249bf96365cd53aa72ededc9a1445671a066bf0d217` |
| `terms/m8_20_1_task_details.md` | `f590716603c4ba6ff80aaf2b02220f6a7b00f85fd40caf7109300e1307338fa1` |
| `terms/m8_20_task_details.md` | `ea42bab2dedcb522bafc8b1f9cad90ac9d76acb75c4b769e149406c09b825114` |
| `test_constants.py` | `bd150f5a8518e19e4974dcbb87198730ba66ae1cfa98cfe87e2d0a979cdd9bf5` |
| `test_driver.py` | `f448be5429948094846fc53be5dd8594a304ca1572fee4aaed5fd30b6baa4253` |
| `test_guard.py` | `87cb96ffb3d4952b1ba7efa757bcec2e6367431406c9b8b1c0a678e2be775127` |
| `test_imports.py` | `77c37995a3b80e79064fc30c36518b23f953923c09afcc903244cc8b4de9119e` |
| `test_loader.py` | `6b19e338bb10c10dfe14ddd7513407b0dc87132a05b883058da02b0d6b953e72` |
| `test_read.py` | `2b228365cbfe642f16a508609e97e4b7627103be41654f7d485da2812a19ff57` |
| `test_verdicts.py` | `06206aebca8a137ca11c1a112dd81eecc9ee89f11b3489622da93c5c83b5a569` |
| `write_guard.py` | `d61d46f25f82c9406d88d346ed8eb2b13d1108fcd7aba6b89e33c80427e709f1` |

## The instrument

- M8.16.1's `instrument/`, its 12 files, through `m8-20/prototype/INSTRUMENT.sha256`, which the manifest holds and `pin.py` checks at import; each file equals its pin.

| file | SHA-256 |
| --- | --- |
| `m8-16-1/instrument/__init__.py` | `ebb8d0440edae25ee0755fa962d24061fbebb502bf5176d3084a422188d2dcdc` |
| `m8-16-1/instrument/basis.py` | `5728c5e8c9532bc4764dd5b9d111f693e5ba86c415d4a2b4f880e8196c66616b` |
| `m8-16-1/instrument/branches.py` | `4e32a8cfd1cd7db4ced242ecddf5e22c9319134029877b78eae74b13b3d1a55f` |
| `m8-16-1/instrument/certified.py` | `1f5dde36bde7edfc3257e7581b2538ab7853693ab8ed1b48dae6dc0e2de343d1` |
| `m8-16-1/instrument/convergence.py` | `02404ab43313eb4d67cb336edbed364d9071187da66dec44bbd4f997cf66bd51` |
| `m8-16-1/instrument/devtools.py` | `3a2d0f7d2c5bd74bdedf2a673989a67cadef25c508424ad25501745c7adb7d0f` |
| `m8-16-1/instrument/functional.py` | `f8f9329f1fa5d2bb1f7e3718d5e5bdfa94e86f9e0dcc4dda308a7f86c0f00d79` |
| `m8-16-1/instrument/group2i.py` | `0a9732afe32b3509976de2e519c0f8da3d4f773d2495c5c2d58d27fe5aaa85f0` |
| `m8-16-1/instrument/linear.py` | `e0fce88f3ed8374f94f6ba329813cfb639f05a2407f9a313f66cbe79744f11c2` |
| `m8-16-1/instrument/newton.py` | `36bd989fe10891ba49757025a908b95569cb7b7ee1901f87299dede2a10fe00f` |
| `m8-16-1/instrument/quadrature.py` | `6c9baf9d1bd3bc8741006490f88fd4a1e134f0cd3a6ffd8f9b7f1a6074e30a71` |
| `m8-16-1/instrument/su2.py` | `60c4f8088a089341e76fb159847784336f4ad6a886a72a1c7683ef86a63b75f6` |

## The environment

- As `FROZEN.json` records it: machine arm64, numpy 2.5.0, platform macOS-15.8.2-arm64-arm-64bit-Mach-O, python 3.13.13, scipy 1.18.0.
- Read again now: machine arm64, numpy 2.5.0, platform macOS-15.8.2-arm64-arm-64bit-Mach-O, python 3.13.13, scipy 1.18.0.
- Differences: none.

## The seed

- The registered seed: `1328199600574039085`.
- Each member's draw: `numpy.random.default_rng([seed, purpose, slot, N, member, e, draw])`, by the identifiers below.

```json
{
 "order": [
  "seed",
  "purpose",
  "slot",
  "N",
  "member",
  "e",
  "draw"
 ],
 "purposes": {
  "directions": 1
 },
 "slots": {
  "R2": 2,
  "R4": 4,
  "R5": 5
 },
 "members": {
  "C2a": 1,
  "C2a_R5": 2,
  "C2b": 3,
  "C3": 4,
  "P5": 5,
  "C3R_R4": 6,
  "T3_R4": 7
 },
 "e": {
  "0.25": 1,
  "0.5": 2,
  "1.0": 4,
  "2.0": 8
 }
}
```

## The stored records and M8.16.1

| file | SHA-256 |
| --- | --- |
| `run/out/C2a.json` | `0165455b6ba66d462888521a5273fc8f0a744d4430c808e2855f5e9d06d3c24f` |
| `run/out/C2a_R5.json` | `387ed7b8e04030a2e10569eedb313ca5713bea92bec5a6bac7bd2e6697e668be` |
| `run/out/C2b.json` | `efd5c21e233f08897f5dc9ded449801bfa3fe8d5e8895b6099b1840dd2b5a0fd` |
| `run/out/C3.json` | `8e7c303c2e7dfe35e39e3f581ace30d537a1f30073389f8e6aa199b30250d469` |
| `run/out/C3R_R4.json` | `21706fd5b2548cdcb0bf8b44d2df0c6b62d34abad41363d0fb1e43a14a5c9fb6` |
| `run/out/P5.json` | `c404e49c2a6e52b0754c97349b01c8097db3271af641bc56071fd72098082bd0` |
| `run/out/T3_R4.json` | `50167d9de8ed1f6e11152a0b48a631669de532ef6d5021abd916ef8ee81b9489` |
| M8.16.1's `run/FROZEN.json` | `c258e299b8f0268e805712b4f087b3533c6e0cd3c37e237bf3d0639540c52a2d` |
| M8.16.1's `run/seeds.py` | `11916c7ccd9c27583933c78b8d79f5c9ed0472c4ade946312acf4cf0bd80d87c` |

## `FROZEN.json`

<details><summary>In full</summary>

```json
{
 "values": {
  "tolerance": {
   "b_g": 0.001,
   "floor_tenth": 0.1
  },
  "ladder": [
   1,
   8,
   16,
   32
  ],
  "window": 0.25,
  "ratio": [
   3.5,
   4.5
  ],
  "ten_floors": 10.0,
  "no_ladder_factor": 2.0,
  "perturbation": {
   "delta": 1e-05,
   "k": [
    1,
    2,
    3
   ]
  },
  "read": {
   "slow_circle": 1.0,
   "rank_cutoff": 1e-08,
   "mode_fraction": 0.001,
   "floor_share": 0.9
  },
  "fft_tolerance": 1e-11,
  "ceilings": {
   "base": 1e-10,
   "floors": 10.0
  },
  "drift": {
   "oscillation": 0.01,
   "allowance": 2.0,
   "floors": 10.0
  },
  "control1_snapshots": [
   "first",
   "middle",
   "last"
  ],
  "agreement": 1e-10,
  "rigid": {
   "point": 1.0,
   "cutoffs": [
    16,
    24
   ],
   "relative": 0.001,
   "development": [
    0.5,
    2.0
   ]
  },
  "admission": {
   "class_line": 1.0,
   "mirror": 1.0
  }
 },
 "members": [
  {
   "member": "C2a",
   "case": "C2a",
   "slot": "R4",
   "N": 16,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C2a.json",
   "duration": 2737.895281536811,
   "k": 1
  },
  {
   "member": "C2a",
   "case": "C2a",
   "slot": "R4",
   "N": 24,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C2a.json",
   "duration": 2739.690524432914,
   "k": 1
  },
  {
   "member": "C2a",
   "case": "C2a",
   "slot": "R4",
   "N": 16,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2a.json",
   "duration": 1403.2012351114845,
   "k": 1
  },
  {
   "member": "C2a",
   "case": "C2a",
   "slot": "R4",
   "N": 24,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2a.json",
   "duration": 1405.014898303077,
   "k": 1
  },
  {
   "member": "C2a",
   "case": "C2a",
   "slot": "R4",
   "N": 32,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2a.json",
   "duration": 1405.0149002466653,
   "k": 1
  },
  {
   "member": "C2a_R5",
   "case": "C2a/R5",
   "slot": "R5",
   "N": 16,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C2a_R5.json",
   "duration": 4875.6589349667,
   "k": 1
  },
  {
   "member": "C2a_R5",
   "case": "C2a/R5",
   "slot": "R5",
   "N": 24,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C2a_R5.json",
   "duration": 4878.790944237005,
   "k": 1
  },
  {
   "member": "C2a_R5",
   "case": "C2a/R5",
   "slot": "R5",
   "N": 16,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2a_R5.json",
   "duration": 2503.8175131101216,
   "k": 1
  },
  {
   "member": "C2a_R5",
   "case": "C2a/R5",
   "slot": "R5",
   "N": 24,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2a_R5.json",
   "duration": 2506.983973766971,
   "k": 1
  },
  {
   "member": "C2a_R5",
   "case": "C2a/R5",
   "slot": "R5",
   "N": 32,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2a_R5.json",
   "duration": 2506.983975102548,
   "k": 1
  },
  {
   "member": "C2b",
   "case": "C2b",
   "slot": "R2",
   "N": 16,
   "eps": 0.25,
   "points": [
    0.25
   ],
   "record": "run/out/C2b.json",
   "duration": 2059.93370557634,
   "k": 1
  },
  {
   "member": "C2b",
   "case": "C2b",
   "slot": "R2",
   "N": 24,
   "eps": 0.25,
   "points": [
    0.25
   ],
   "record": "run/out/C2b.json",
   "duration": 2061.2808050156564,
   "k": 1
  },
  {
   "member": "C2b",
   "case": "C2b",
   "slot": "R2",
   "N": 16,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C2b.json",
   "duration": 521.0603552583466,
   "k": 1
  },
  {
   "member": "C2b",
   "case": "C2b",
   "slot": "R2",
   "N": 24,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C2b.json",
   "duration": 522.4154676081661,
   "k": 1
  },
  {
   "member": "C2b",
   "case": "C2b",
   "slot": "R2",
   "N": 16,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2b.json",
   "duration": 264.5938416248716,
   "k": 1
  },
  {
   "member": "C2b",
   "case": "C2b",
   "slot": "R2",
   "N": 24,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2b.json",
   "duration": 265.9595585161632,
   "k": 1
  },
  {
   "member": "C2b",
   "case": "C2b",
   "slot": "R2",
   "N": 32,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C2b.json",
   "duration": 265.95956361768145,
   "k": 1
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 16,
   "eps": 0.25,
   "points": [
    0.25
   ],
   "record": "run/out/C3.json",
   "duration": 1212.9496995046143,
   "k": 3
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 24,
   "eps": 0.25,
   "points": [
    0.25
   ],
   "record": "run/out/C3.json",
   "duration": 1213.722239056278,
   "k": 3
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 16,
   "eps": 0.5,
   "points": [
    0.25,
    0.5
   ],
   "record": "run/out/C3.json",
   "duration": 609.2042871480379,
   "k": 3
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 24,
   "eps": 0.5,
   "points": [
    0.25,
    0.5
   ],
   "record": "run/out/C3.json",
   "duration": 609.9796420154466,
   "k": 3
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 16,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C3.json",
   "duration": 307.32114869478175,
   "k": 3
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 24,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C3.json",
   "duration": 308.1023329628878,
   "k": 3
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 16,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C3.json",
   "duration": 156.35814444102786,
   "k": 3
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 24,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C3.json",
   "duration": 157.150948582296,
   "k": 3
  },
  {
   "member": "C3",
   "case": "C3",
   "slot": "R4",
   "N": 32,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C3.json",
   "duration": 157.15099538845317,
   "k": 3
  },
  {
   "member": "P5",
   "case": "P5",
   "slot": "R4",
   "N": 16,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/P5.json",
   "duration": 6704.084951806577,
   "k": 1
  },
  {
   "member": "P5",
   "case": "P5",
   "slot": "R4",
   "N": 24,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/P5.json",
   "duration": 6721.641220043241,
   "k": 1
  },
  {
   "member": "P5",
   "case": "P5",
   "slot": "R4",
   "N": 16,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/P5.json",
   "duration": 3390.4981981010965,
   "k": 1
  },
  {
   "member": "P5",
   "case": "P5",
   "slot": "R4",
   "N": 24,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/P5.json",
   "duration": 3408.177746152573,
   "k": 1
  },
  {
   "member": "P5",
   "case": "P5",
   "slot": "R4",
   "N": 32,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/P5.json",
   "duration": 3408.179038491343,
   "k": 1
  },
  {
   "member": "C3R_R4",
   "case": "C3R/R4",
   "slot": "R4",
   "N": 16,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C3R_R4.json",
   "duration": 5442.6485515954255,
   "k": 1
  },
  {
   "member": "C3R_R4",
   "case": "C3R/R4",
   "slot": "R4",
   "N": 24,
   "eps": 1.0,
   "points": [
    0.25,
    0.5,
    1.0
   ],
   "record": "run/out/C3R_R4.json",
   "duration": 5444.562018916301,
   "k": 1
  },
  {
   "member": "C3R_R4",
   "case": "C3R/R4",
   "slot": "R4",
   "N": 16,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C3R_R4.json",
   "duration": 2759.1900871218145,
   "k": 1
  },
  {
   "member": "C3R_R4",
   "case": "C3R/R4",
   "slot": "R4",
   "N": 24,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C3R_R4.json",
   "duration": 2753.7255734415635,
   "k": 1
  },
  {
   "member": "C3R_R4",
   "case": "C3R/R4",
   "slot": "R4",
   "N": 32,
   "eps": 2.0,
   "points": [
    0.25,
    0.5,
    1.0,
    2.0
   ],
   "record": "run/out/C3R_R4.json",
   "duration": 2753.724758125227,
   "k": 1
  },
  {
   "member": "T3_R4",
   "case": "T3/R4",
   "slot": "R4",
   "N": 16,
   "eps": 1.0,
   "points": [
    0.25,
    0.3535533905932738,
    0.5,
    0.7071067811865476,
    1.0
   ],
   "record": "run/out/T3_R4.json",
   "duration": 492.7419115428684,
   "k": 2
  },
  {
   "member": "T3_R4",
   "case": "T3/R4",
   "slot": "R4",
   "N": 24,
   "eps": 1.0,
   "points": [
    0.25,
    0.3535533905932738,
    0.5,
    0.7071067811865476,
    1.0
   ],
   "record": "run/out/T3_R4.json",
   "duration": 494.45218191120307,
   "k": 2
  },
  {
   "member": "T3_R4",
   "case": "T3/R4",
   "slot": "R4",
   "N": 16,
   "eps": 2.0,
   "points": [
    0.25,
    0.3535533905932738,
    0.5,
    0.7071067811865476,
    1.0,
    1.4142135623730951,
    2.0
   ],
   "record": "run/out/T3_R4.json",
   "duration": 244.55041733085267,
   "k": 2
  },
  {
   "member": "T3_R4",
   "case": "T3/R4",
   "slot": "R4",
   "N": 24,
   "eps": 2.0,
   "points": [
    0.25,
    0.3535533905932738,
    0.5,
    0.7071067811865476,
    1.0,
    1.4142135623730951,
    2.0
   ],
   "record": "run/out/T3_R4.json",
   "duration": 246.23599245463552,
   "k": 2
  },
  {
   "member": "T3_R4",
   "case": "T3/R4",
   "slot": "R4",
   "N": 32,
   "eps": 2.0,
   "points": [
    0.25,
    0.3535533905932738,
    0.5,
    0.7071067811865476,
    1.0,
    1.4142135623730951,
    2.0
   ],
   "record": "run/out/T3_R4.json",
   "duration": 246.23593189912992,
   "k": 2
  }
 ],
 "records": {
  "run/out/C2a.json": "0165455b6ba66d462888521a5273fc8f0a744d4430c808e2855f5e9d06d3c24f",
  "run/out/C2a_R5.json": "387ed7b8e04030a2e10569eedb313ca5713bea92bec5a6bac7bd2e6697e668be",
  "run/out/C2b.json": "efd5c21e233f08897f5dc9ded449801bfa3fe8d5e8895b6099b1840dd2b5a0fd",
  "run/out/C3.json": "8e7c303c2e7dfe35e39e3f581ace30d537a1f30073389f8e6aa199b30250d469",
  "run/out/P5.json": "c404e49c2a6e52b0754c97349b01c8097db3271af641bc56071fd72098082bd0",
  "run/out/C3R_R4.json": "21706fd5b2548cdcb0bf8b44d2df0c6b62d34abad41363d0fb1e43a14a5c9fb6",
  "run/out/T3_R4.json": "50167d9de8ed1f6e11152a0b48a631669de532ef6d5021abd916ef8ee81b9489"
 },
 "m8161": {
  "frozen_sha256": "c258e299b8f0268e805712b4f087b3533c6e0cd3c37e237bf3d0639540c52a2d",
  "seeds_sha256": "11916c7ccd9c27583933c78b8d79f5c9ed0472c4ade946312acf4cf0bd80d87c"
 },
 "floors": {
  "A": {
   "R1/16/strang": {
    "rev": 5.5543982982721895e-15,
    "charge": 1.0496171329843618e-15,
    "equiv": 5.556490700840751e-15,
    "energy": 9.40466141568501e-16,
    "energy_ladder": [
     9.40466141568501e-16,
     1.2091707534452155e-15,
     2.015284589075359e-15,
     4.030569178150718e-15,
     4.299273790027433e-15,
     6.0458537672260774e-15
    ],
    "h": 0.03287327338059928,
    "steps": 609
   },
   "R1/24/strang": {
    "rev": 1.6386857697664654e-14,
    "charge": 2.2915305346070758e-15,
    "equiv": 7.168087782883646e-15,
    "energy": 1.0106108125653878e-15,
    "energy_ladder": [
     1.0106108125653878e-15,
     2.694962166841034e-15,
     1.2351909931354739e-15,
     1.4597711737055602e-15,
     3.4809927988363356e-15,
     4.37931352111668e-15
    ],
    "h": 0.012190446772048178,
    "steps": 1641
   },
   "R2/16/strang": {
    "rev": 3.0100923556912862e-15,
    "charge": 1.0630496464103978e-15,
    "equiv": 2.685624877512981e-15,
    "energy": 1.5914536592930572e-15,
    "energy_ladder": [
     1.5914536592930572e-15,
     7.957268296465286e-16,
     1.4323082933637513e-15,
     2.22803512301028e-15,
     3.5011980504447256e-15,
     1.5914536592930572e-15
    ],
    "h": 0.06829458874763544,
    "steps": 293
   },
   "R2/24/strang": {
    "rev": 4.8445965969639604e-15,
    "charge": 5.594998139002096e-16,
    "equiv": 3.879219425435806e-15,
    "energy": 5.353564407217214e-16,
    "energy_ladder": [
     5.353564407217214e-16,
     5.353564407217214e-16,
     1.962973615979645e-15,
     1.962973615979645e-15,
     1.7845214690724047e-15,
     7.316538023196858e-15
    ],
    "h": 0.03267288679446985,
    "steps": 613
   },
   "R3/16/strang": {
    "rev": 7.362408917378845e-15,
    "charge": 5.158875221389542e-16,
    "equiv": 3.790183871173799e-15,
    "energy": 1.0715728151809289e-15,
    "energy_ladder": [
     1.0715728151809289e-15,
     8.572582521447431e-16,
     2.1431456303618577e-15,
     6.215122328049387e-15,
     2.1431456303618577e-15,
     3.4290330085789723e-15
    ],
    "h": 0.03387003104259268,
    "steps": 591
   },
   "R3/24/strang": {
    "rev": 1.0200458981468915e-14,
    "charge": 7.75233151475114e-16,
    "equiv": 5.875450823783906e-15,
    "energy": 1.0894996828573192e-15,
    "energy_ladder": [
     1.0894996828573192e-15,
     7.263331219048795e-16,
     1.9974160852384186e-15,
     3.086915768095738e-15,
     2.1789993657146384e-15,
     1.6342495242859789e-15
    ],
    "h": 0.01689096779654828,
    "steps": 1185
   },
   "R4/16/strang": {
    "rev": 2.6024288566892007e-15,
    "charge": 6.730369402342476e-16,
    "equiv": 3.143992943512132e-15,
    "energy": 6.178141864254724e-16,
    "energy_ladder": [
     6.178141864254724e-16,
     9.267212796382086e-16,
     1.2356283728509447e-15,
     1.544535466063681e-15,
     1.390081919457313e-15,
     2.780163838914626e-15
    ],
    "h": 0.055791548806278436,
    "steps": 359
   },
   "R4/24/strang": {
    "rev": 6.3303453514693994e-15,
    "charge": 2.403703357979455e-16,
    "equiv": 4.400761230563521e-15,
    "energy": 6.631830045673652e-16,
    "energy_ladder": [
     6.631830045673652e-16,
     6.631830045673652e-16,
     9.947745068510479e-16,
     1.8237532625602543e-15,
     1.4921617602765717e-15,
     3.8133022762623504e-15
    ],
    "h": 0.027572398133348105,
    "steps": 726
   },
   "R5/16/strang": {
    "rev": 3.4827689557319763e-15,
    "charge": 1.7627157958516003e-16,
    "equiv": 3.5304798922884817e-15,
    "energy": 6.351159340673824e-16,
    "energy_ladder": [
     6.351159340673824e-16,
     3.175579670336912e-16,
     6.351159340673824e-16,
     1.2702318681347648e-15,
     1.5877898351684559e-15,
     1.905347802202147e-15
    ],
    "h": 0.05790759002569181,
    "steps": 346
   },
   "R5/24/strang": {
    "rev": 5.852138112055902e-15,
    "charge": 2.003086131649546e-16,
    "equiv": 4.604467180119076e-15,
    "energy": 7.573448536370224e-16,
    "energy_ladder": [
     7.573448536370224e-16,
     3.786724268185112e-16,
     7.573448536370224e-16,
     9.46681067046278e-16,
     3.408051841366601e-15,
     2.461370774320323e-15
    ],
    "h": 0.028535000260967464,
    "steps": 701
   }
  },
  "B": {
   "16": {
    "R1/strang/0": {
     "state_t5": 5.6533421793105246e-15,
     "state_max": 3.097730538414572e-13,
     "energy": 2.412884706852007e-14,
     "energy_drift": 2.0610816329006625e-14,
     "h": 0.0664554830306865,
     "steps": 30096
    },
    "R1/strang/1": {
     "state_t5": 7.75438391536908e-15,
     "state_max": 3.185180772275972e-13,
     "energy": 1.4802973661668755e-14,
     "energy_drift": 1.0371969890539331e-14,
     "h": 0.03322774151534325,
     "steps": 60192
    },
    "R1/strang/2": {
     "state_t5": 5.745353870375275e-15,
     "state_max": 3.7497680756017317e-13,
     "energy": 2.0872192862952943e-14,
     "energy_drift": 6.663551952386283e-15,
     "h": 0.016613870757671626,
     "steps": 120384
    },
    "R1/strang/3": {
     "state_t5": 1.092622656134025e-14,
     "state_max": 2.7893911334217004e-13,
     "energy": 7.283063041541027e-14,
     "energy_drift": 5.3509576666955224e-14,
     "h": 0.008306935378835813,
     "steps": 240768
    },
    "R1/strang/4": {
     "state_t5": 1.610065630586201e-14,
     "state_max": 3.8760726462963857e-13,
     "energy": 9.000207986294602e-14,
     "energy_drift": 7.051041557059377e-14,
     "h": 0.0041534676894179065,
     "steps": 481536
    },
    "R1/strang/5": {
     "state_t5": 1.482664816174741e-14,
     "state_max": 3.5081284181934765e-13,
     "energy": 1.1427895666808277e-13,
     "energy_drift": 8.903568034613039e-14,
     "h": 0.0020767338447089533,
     "steps": 963072
    },
    "R3/strang/0": {
     "state_t5": 4.748177831511394e-15,
     "state_max": 8.343202542917045e-13,
     "energy": 1.887379141862766e-14,
     "energy_drift": 9.472226184556793e-15,
     "h": 0.06864940393910977,
     "steps": 29136
    },
    "R3/strang/1": {
     "state_t5": 2.6623177452482138e-15,
     "state_max": 9.104642223642954e-13,
     "energy": 4.2743586448068527e-14,
     "energy_drift": 5.5116684760098526e-15,
     "h": 0.03432470196955489,
     "steps": 58272
    },
    "R3/strang/2": {
     "state_t5": 6.123432229507565e-15,
     "state_max": 8.910983303092546e-13,
     "energy": 6.394884621840902e-14,
     "energy_drift": 6.070210131549904e-14,
     "h": 0.017162350984777443,
     "steps": 116544
    },
    "R3/strang/3": {
     "state_t5": 8.807195928038976e-15,
     "state_max": 6.631532946226278e-13,
     "energy": 1.1590728377086634e-13,
     "energy_drift": 5.3041905459908197e-14,
     "h": 0.008581175492388722,
     "steps": 233088
    },
    "R3/strang/4": {
     "state_t5": 2.570358500683324e-14,
     "state_max": 1.029340385260579e-12,
     "energy": 7.127631818093505e-14,
     "energy_drift": 5.08200873533669e-14,
     "h": 0.004290587746194361,
     "steps": 466176
    },
    "R3/strang/5": {
     "state_t5": 1.395482699439426e-14,
     "state_max": 9.938837665557624e-13,
     "energy": 1.3944401189291966e-13,
     "energy_drift": 7.442530400186208e-14,
     "h": 0.0021452938730971804,
     "steps": 932352
    }
   },
   "24": {
    "R1/strang/0": {
     "state_t5": 4.316951298528703e-15,
     "state_max": 4.882032807925729e-13,
     "energy": 2.6053233644537015e-14,
     "energy_drift": 2.534384438724406e-14,
     "h": 0.039960475326437164,
     "steps": 50050
    },
    "R1/strang/1": {
     "state_t5": 1.0271935055394288e-14,
     "state_max": 3.561055419074838e-13,
     "energy": 2.1316282072803012e-14,
     "energy_drift": 2.765390684048007e-16,
     "h": 0.019980237663218582,
     "steps": 100100
    },
    "R1/strang/2": {
     "state_t5": 8.424308737618427e-15,
     "state_max": 4.0045571073599533e-13,
     "energy": 4.7961634663806775e-14,
     "energy_drift": 9.226348918596542e-15,
     "h": 0.009990118831609291,
     "steps": 200200
    },
    "R1/strang/3": {
     "state_t5": 1.3888414124953354e-14,
     "state_max": 4.249570201170749e-13,
     "energy": 8.097226592932811e-14,
     "energy_drift": 5.991403769308465e-14,
     "h": 0.0049950594158046455,
     "steps": 400400
    },
    "R1/strang/4": {
     "state_t5": 1.808780521383794e-14,
     "state_max": 4.395419128827874e-13,
     "energy": 8.733754460384567e-14,
     "energy_drift": 9.520929573282298e-14,
     "h": 0.0024975297079023228,
     "steps": 800800
    },
    "R1/strang/5": {
     "state_t5": 2.3322302664586813e-14,
     "state_max": 5.743279036580591e-13,
     "energy": 1.595760560727892e-13,
     "energy_drift": 7.821796638438725e-14,
     "h": 0.0012487648539511614,
     "steps": 1601600
    },
    "R3/strang/0": {
     "state_t5": 9.037344517429931e-15,
     "state_max": 4.785678109713883e-13,
     "energy": 2.531308496145357e-14,
     "energy_drift": 1.6214891809398477e-15,
     "h": 0.04059178474094093,
     "steps": 49275
    },
    "R3/strang/1": {
     "state_t5": 9.657039242426e-15,
     "state_max": 5.668699160132506e-13,
     "energy": 5.284661597215745e-14,
     "energy_drift": 5.015491688067792e-14,
     "h": 0.020295892370470466,
     "steps": 98550
    },
    "R3/strang/2": {
     "state_t5": 1.4734543282756488e-14,
     "state_max": 7.475118083801126e-13,
     "energy": 3.7969627442180354e-14,
     "energy_drift": 4.0072851974109835e-15,
     "h": 0.010147946185235233,
     "steps": 197100
    },
    "R3/strang/3": {
     "state_t5": 1.009354445835608e-14,
     "state_max": 4.978295147449941e-13,
     "energy": 5.795364188543317e-14,
     "energy_drift": 2.710770130643649e-14,
     "h": 0.0050739730926176166,
     "steps": 394200
    },
    "R3/strang/4": {
     "state_t5": 2.4306030948934343e-14,
     "state_max": 5.429868083618614e-13,
     "energy": 5.129230373768223e-14,
     "energy_drift": 3.8036240823657866e-14,
     "h": 0.0025369865463088083,
     "steps": 788400
    },
    "R3/strang/5": {
     "state_t5": 2.4678071435808655e-14,
     "state_max": 5.369224629862695e-13,
     "energy": 4.618527782440651e-14,
     "energy_drift": 1.7037133125605637e-14,
     "h": 0.0012684932731544041,
     "steps": 1576800
    }
   }
  },
  "c3": {
   "R1/16/1": 0.0,
   "R1/16/11": 0.0,
   "R1/16/13": 0.0,
   "R1/24/1": 1.2509268882771003e-16,
   "R1/24/11": 0.0,
   "R1/24/13": 1.2412670766236363e-16,
   "R1/24/19": 1.735505881553374e-16,
   "R1/24/21": 1.5773895969527673e-16,
   "R1/24/23": 1.445701445694388e-16,
   "R2/16/7": 1.483597921805437e-16,
   "R2/16/13": 0.0,
   "R2/24/7": 4.3675940223888603e-16,
   "R2/24/13": 1.2412670766236363e-16,
   "R2/24/17": 0.0,
   "R2/24/19": 1.735505881553374e-16,
   "R2/24/23": 1.445701445694388e-16,
   "R3/16/2": 0.0,
   "R3/16/10": 2.149937642474629e-16,
   "R3/16/12": 0.0,
   "R3/16/14": 1.5735932265943407e-16,
   "R3/24/2": 0.0,
   "R3/24/10": 1.5823112613210482e-16,
   "R3/24/12": 2.674594189620659e-16,
   "R3/24/14": 1.1581332565128723e-16,
   "R3/24/18": 0.0,
   "R3/24/20": 0.0,
   "R3/24/22": 1.5086745922116257e-16,
   "R3/24/24": 0.0,
   "R4/16/10": 2.149937642474629e-16,
   "R4/16/14": 1.5735932265943407e-16,
   "R4/16/16": 1.3877787807814457e-16,
   "R4/24/10": 0.0,
   "R4/24/14": 2.3162665130257446e-16,
   "R4/24/16": 2.042755054537624e-16,
   "R4/24/18": 1.8270956653309668e-16,
   "R4/24/20": 0.0,
   "R4/24/22": 1.5086745922116257e-16,
   "R4/24/24": 1.3877787807814457e-16,
   "R5/16/6": 0.0,
   "R5/16/8": 2.6331251014325253e-16,
   "R5/16/12": 0.0,
   "R5/16/14": 1.5735932265943407e-16,
   "R5/16/16": 0.0,
   "R5/24/6": 0.0,
   "R5/24/8": 0.0,
   "R5/24/12": 0.0,
   "R5/24/14": 1.1581332565128723e-16,
   "R5/24/16": 2.042755054537624e-16,
   "R5/24/18": 0.0,
   "R5/24/20": 0.0,
   "R5/24/22": 1.5086745922116257e-16,
   "R5/24/24": 1.3877787807814457e-16
  },
  "charges": {
   "R2/16": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R2",
    "N": 16,
    "T": 2059.93370557634,
    "margin": 0.09428090415820635,
    "h": 0.0018842618201854377,
    "steps": 1093282,
    "every": 32,
    "reads": [
     {
      "member": "C2b",
      "eps": 0.25,
      "T": 2059.93370557634,
      "finest": 32,
      "h0_bound": 0.08694923697629292,
      "free_h0": 0.09428090415820635,
      "steps": 758120,
      "m": 0.24827172837041409,
      "eps_reached": 0.24999999950245666
     },
     {
      "member": "C2b",
      "eps": 1.0,
      "T": 521.0603552583466,
      "finest": 32,
      "h0_bound": 0.07207004498198175,
      "free_h0": 0.09428090415820635,
      "steps": 231358,
      "m": 0.9931794854374608,
      "eps_reached": 0.9999999971855331
     },
     {
      "member": "C2b",
      "eps": 2.0,
      "T": 264.5938416248716,
      "finest": 32,
      "h0_bound": 0.06029637824593401,
      "free_h0": 0.09428090415820635,
      "steps": 140424,
      "m": 1.9865989927256034,
      "eps_reached": 1.9999999789746425
     }
    ],
    "floor": 5.130613293464927e-14,
    "observations": 34165
   },
   "R2/24": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R2",
    "N": 24,
    "T": 2061.2808050156564,
    "margin": 0.06405126152203486,
    "h": 0.0010628946044039808,
    "steps": 1939370,
    "every": 32,
    "reads": [
     {
      "member": "C2b",
      "eps": 0.25,
      "T": 2061.2808050156564,
      "finest": 1,
      "h0_bound": 0.05596787629079445,
      "free_h0": 0.06405126152203486,
      "steps": 36830,
      "m": 0.2482728944715254,
      "eps_reached": 0.24999999934364325
     },
     {
      "member": "C2b",
      "eps": 1.0,
      "T": 522.4154676081661,
      "finest": 1,
      "h0_bound": 0.04266708811642785,
      "free_h0": 0.06405126152203486,
      "steps": 12244,
      "m": 0.9931976543299961,
      "eps_reached": 0.9999999963209589
     },
     {
      "member": "C2b",
      "eps": 2.0,
      "T": 265.9595585161632,
      "finest": 32,
      "h0_bound": 0.03401262734092739,
      "free_h0": 0.06405126152203486,
      "steps": 250222,
      "m": 1.986669163220008,
      "eps_reached": 1.9999999728020725
     }
    ],
    "floor": 4.6249653366526074e-14,
    "observations": 60605
   },
   "R2/32": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R2",
    "N": 32,
    "T": 265.95956361768145,
    "margin": 0.048507125007266595,
    "h": 0.022924921326308967,
    "steps": 11604,
    "every": 1,
    "reads": [
     {
      "member": "C2b",
      "eps": 2.0,
      "T": 265.95956361768145,
      "finest": 1,
      "h0_bound": 0.022924921326308967,
      "free_h0": 0.048507125007266595,
      "steps": 11602,
      "m": 1.9866691633540767,
      "eps_reached": 1.99999997280203
     }
    ],
    "floor": 1.1329871231479246e-15,
    "observations": 11604
   },
   "R4/16": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R4",
    "N": 16,
    "T": 6704.084951806577,
    "margin": 0.09428090415820635,
    "h": 0.0016443684999838024,
    "steps": 4077055,
    "every": 32,
    "reads": [
     {
      "member": "C2a",
      "eps": 1.0,
      "T": 2737.895281536811,
      "finest": 32,
      "h0_bound": 0.06532401098351714,
      "free_h0": 0.09428090415820635,
      "steps": 1341202,
      "m": 0.9992394799384804,
      "eps_reached": 0.9999999999545608
     },
     {
      "member": "C2a",
      "eps": 2.0,
      "T": 1403.2012351114845,
      "finest": 32,
      "h0_bound": 0.05261979200261553,
      "free_h0": 0.09428090415820635,
      "steps": 853338,
      "m": 1.9985095906836652,
      "eps_reached": 1.9999999996632454
     },
     {
      "member": "C3",
      "eps": 0.25,
      "T": 1212.9496995046143,
      "finest": 32,
      "h0_bound": 0.08377230482833156,
      "free_h0": 0.09428090415820635,
      "steps": 463333,
      "m": 0.20434578817111315,
      "eps_reached": 0.24999995678244602
     },
     {
      "member": "C3",
      "eps": 0.5,
      "T": 609.2042871480379,
      "finest": 32,
      "h0_bound": 0.076072474868228,
      "free_h0": 0.09428090415820635,
      "steps": 256263,
      "m": 0.40881165585408,
      "eps_reached": 0.49999993544442134
     },
     {
      "member": "C3",
      "eps": 1.0,
      "T": 307.32114869478175,
      "finest": 32,
      "h0_bound": 0.0653240154198813,
      "free_h0": 0.09428090415820635,
      "steps": 150547,
      "m": 0.8181025076097084,
      "eps_reached": 0.999999743942972
     },
     {
      "member": "C3",
      "eps": 2.0,
      "T": 156.35814444102786,
      "finest": 32,
      "h0_bound": 0.05261979199948168,
      "free_h0": 0.09428090415820635,
      "steps": 95088,
      "m": 1.6381149809075952,
      "eps_reached": 1.9999999999959428
     },
     {
      "member": "P5",
      "eps": 1.0,
      "T": 6704.084951806577,
      "finest": 32,
      "h0_bound": 0.0653240109827998,
      "free_h0": 0.09428090415820635,
      "steps": 3284103,
      "m": 0.8465547227860045,
      "eps_reached": 0.999999999995957
     },
     {
      "member": "P5",
      "eps": 2.0,
      "T": 3390.4981981010965,
      "finest": 32,
      "h0_bound": 0.05261979199987402,
      "free_h0": 0.09428090415820635,
      "steps": 2061885,
      "m": 1.6977106617542765,
      "eps_reached": 1.9999999999542908
     },
     {
      "member": "C3R_R4",
      "eps": 1.0,
      "T": 5442.6485515954255,
      "finest": 32,
      "h0_bound": 0.06532401098280989,
      "free_h0": 0.09428090415820635,
      "steps": 2666168,
      "m": 0.8466770866822463,
      "eps_reached": 0.9999999999953744
     },
     {
      "member": "C3R_R4",
      "eps": 2.0,
      "T": 2759.1900871218145,
      "finest": 32,
      "h0_bound": 0.052619791999838544,
      "free_h0": 0.09428090415820635,
      "steps": 1677964,
      "m": 1.698047877269483,
      "eps_reached": 1.9999999999580567
     },
     {
      "member": "T3_R4",
      "eps": 1.0,
      "T": 492.7419115428684,
      "finest": 32,
      "h0_bound": 0.06532401225728353,
      "free_h0": 0.09428090415820635,
      "steps": 241378,
      "m": 0.7363971253624437,
      "eps_reached": 0.9999999264486519
     },
     {
      "member": "T3_R4",
      "eps": 2.0,
      "T": 244.55041733085267,
      "finest": 32,
      "h0_bound": 0.05261979745580542,
      "free_h0": 0.09428090415820635,
      "steps": 148720,
      "m": 1.4747226194308538,
      "eps_reached": 1.9999994207401883
     }
    ],
    "floor": 7.130986628672385e-14,
    "observations": 127407
   },
   "R4/24": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R4",
    "N": 24,
    "T": 6721.641220043241,
    "margin": 0.06405126152203486,
    "h": 0.0010246967844276718,
    "steps": 6559702,
    "every": 31,
    "reads": [
     {
      "member": "C2a",
      "eps": 1.0,
      "T": 2739.690524432914,
      "finest": 1,
      "h0_bound": 0.0415213029011209,
      "free_h0": 0.06405126152203486,
      "steps": 65983,
      "m": 0.9992398417856372,
      "eps_reached": 0.9999999999525073
     },
     {
      "member": "C2a",
      "eps": 2.0,
      "T": 1405.014898303077,
      "finest": 1,
      "h0_bound": 0.0327902971038218,
      "free_h0": 0.06405126152203486,
      "steps": 42849,
      "m": 1.998510987236442,
      "eps_reached": 1.9999999996486508
     },
     {
      "member": "C3",
      "eps": 0.25,
      "T": 1213.722239056278,
      "finest": 1,
      "h0_bound": 0.055339429006851834,
      "free_h0": 0.06405126152203486,
      "steps": 21933,
      "m": 0.2043650892827445,
      "eps_reached": 0.24999992457858156
     },
     {
      "member": "C3",
      "eps": 0.5,
      "T": 609.9796420154466,
      "finest": 1,
      "h0_bound": 0.04937568640508078,
      "free_h0": 0.06405126152203486,
      "steps": 12354,
      "m": 0.4088886704037274,
      "eps_reached": 0.4999998877293734
     },
     {
      "member": "C3",
      "eps": 1.0,
      "T": 308.1023329628878,
      "finest": 1,
      "h0_bound": 0.04152130833247816,
      "free_h0": 0.06405126152203486,
      "steps": 7421,
      "m": 0.8184085307291882,
      "eps_reached": 0.9999995577336094
     },
     {
      "member": "C3",
      "eps": 2.0,
      "T": 157.150948582296,
      "finest": 32,
      "h0_bound": 0.032790297101685496,
      "free_h0": 0.06405126152203486,
      "steps": 153364,
      "m": 1.6393235515610258,
      "eps_reached": 1.9999999999882263
     },
     {
      "member": "P5",
      "eps": 1.0,
      "T": 6721.641220043241,
      "finest": 1,
      "h0_bound": 0.04152130290061614,
      "free_h0": 0.06405126152203486,
      "steps": 161885,
      "m": 0.8468490334174732,
      "eps_reached": 0.9999999999936051
     },
     {
      "member": "P5",
      "eps": 2.0,
      "T": 3408.177746152573,
      "finest": 1,
      "h0_bound": 0.03279029710206411,
      "free_h0": 0.06405126152203486,
      "steps": 103939,
      "m": 1.6988607709072387,
      "eps_reached": 1.9999999999280433
     },
     {
      "member": "C3R_R4",
      "eps": 1.0,
      "T": 5444.562018916301,
      "finest": 1,
      "h0_bound": 0.041521302900626174,
      "free_h0": 0.06405126152203486,
      "steps": 131127,
      "m": 0.8469684681106615,
      "eps_reached": 0.999999999992788
     },
     {
      "member": "C3R_R4",
      "eps": 2.0,
      "T": 2753.7255734415635,
      "finest": 1,
      "h0_bound": 0.0327902971020389,
      "free_h0": 0.06405126152203486,
      "steps": 83980,
      "m": 1.699198232805694,
      "eps_reached": 1.9999999999320508
     },
     {
      "member": "T3_R4",
      "eps": 1.0,
      "T": 494.45218191120307,
      "finest": 1,
      "h0_bound": 0.04152130552122605,
      "free_h0": 0.06405126152203486,
      "steps": 11909,
      "m": 0.7370864581265242,
      "eps_reached": 0.999999786624592
     },
     {
      "member": "T3_R4",
      "eps": 2.0,
      "T": 246.23599245463552,
      "finest": 1,
      "h0_bound": 0.03279029710164079,
      "free_h0": 0.06405126152203486,
      "steps": 7510,
      "m": 1.4774601496283997,
      "eps_reached": 1.9999999999953317
     }
    ],
    "floor": 1.9181552796676054e-14,
    "observations": 211603
   },
   "R4/32": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R4",
    "N": 32,
    "T": 3408.179038491343,
    "margin": 0.048507125007266595,
    "h": 0.02238003431085497,
    "steps": 152289,
    "every": 1,
    "reads": [
     {
      "member": "C2a",
      "eps": 2.0,
      "T": 1405.0149002466653,
      "finest": 1,
      "h0_bound": 0.02238003431244286,
      "free_h0": 0.048507125007266595,
      "steps": 62780,
      "m": 1.9985109872380682,
      "eps_reached": 1.9999999996486437
     },
     {
      "member": "C3",
      "eps": 2.0,
      "T": 157.15099538845317,
      "finest": 1,
      "h0_bound": 0.022380034310887514,
      "free_h0": 0.048507125007266595,
      "steps": 7022,
      "m": 1.6393236343212874,
      "eps_reached": 1.9999999999882263
     },
     {
      "member": "P5",
      "eps": 2.0,
      "T": 3408.179038491343,
      "finest": 1,
      "h0_bound": 0.022380034311163192,
      "free_h0": 0.048507125007266595,
      "steps": 152287,
      "m": 1.6988608523811002,
      "eps_reached": 1.9999999999280362
     },
     {
      "member": "C3R_R4",
      "eps": 2.0,
      "T": 2753.724758125227,
      "finest": 1,
      "h0_bound": 0.02238003431114487,
      "free_h0": 0.048507125007266595,
      "steps": 123044,
      "m": 1.6991983031388953,
      "eps_reached": 1.9999999999320366
     },
     {
      "member": "T3_R4",
      "eps": 2.0,
      "T": 246.23593189912992,
      "finest": 1,
      "h0_bound": 0.02238003431085497,
      "free_h0": 0.048507125007266595,
      "steps": 11003,
      "m": 1.4774602145515132,
      "eps_reached": 1.9999999999953317
     }
    ],
    "floor": 5.14492672914186e-15,
    "observations": 152289
   },
   "R5/16": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R5",
    "N": 16,
    "T": 4875.6589349667,
    "margin": 0.09428090415820635,
    "h": 0.0016947056536337777,
    "steps": 2877051,
    "every": 32,
    "reads": [
     {
      "member": "C2a_R5",
      "eps": 1.0,
      "T": 4875.6589349667,
      "finest": 32,
      "h0_bound": 0.06681717563207548,
      "free_h0": 0.09428090415820635,
      "steps": 2335045,
      "m": 0.9995722638282281,
      "eps_reached": 0.9999999999849933
     },
     {
      "member": "C2a_R5",
      "eps": 2.0,
      "T": 2503.8175131101216,
      "finest": 32,
      "h0_bound": 0.054230580916280885,
      "free_h0": 0.09428090415820635,
      "steps": 1477436,
      "m": 1.9991621257056678,
      "eps_reached": 1.9999999998891198
     }
    ],
    "floor": 2.0800046391048885e-14,
    "observations": 89907
   },
   "R5/24": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R5",
    "N": 24,
    "T": 4878.790944237005,
    "margin": 0.06405126152203486,
    "h": 0.03221408494316174,
    "steps": 151451,
    "every": 1,
    "reads": [
     {
      "member": "C2a_R5",
      "eps": 1.0,
      "T": 4878.790944237005,
      "finest": 1,
      "h0_bound": 0.04094479828980275,
      "free_h0": 0.06405126152203486,
      "steps": 119156,
      "m": 0.9995724632796101,
      "eps_reached": 0.9999999999843396
     },
     {
      "member": "C2a_R5",
      "eps": 2.0,
      "T": 2506.983973766971,
      "finest": 1,
      "h0_bound": 0.03221408494316174,
      "free_h0": 0.06405126152203486,
      "steps": 77823,
      "m": 1.999162894418474,
      "eps_reached": 1.9999999998845297
     }
    ],
    "floor": 4.022196952352288e-15,
    "observations": 151451
   },
   "R5/32": {
    "part": "charges",
    "cubic_on": false,
    "slot": "R5",
    "N": 32,
    "T": 2506.983975102548,
    "margin": 0.048507125007266595,
    "h": 0.022140057127244487,
    "steps": 113236,
    "every": 1,
    "reads": [
     {
      "member": "C2a_R5",
      "eps": 2.0,
      "T": 2506.983975102548,
      "finest": 1,
      "h0_bound": 0.022140057127244487,
      "free_h0": 0.048507125007266595,
      "steps": 113233,
      "m": 1.9991628944188502,
      "eps_reached": 1.9999999998845297
     }
    ],
    "floor": 5.392307866400578e-15,
    "observations": 113236
   }
  },
  "cubic": {
   "R1/16": {
    "phase": 4.956226933471166e-16,
    "right_su2": 2.37383358414602e-15
   },
   "R1/24": {
    "phase": 1.058852971667437e-15,
    "right_su2": 2.960980108490988e-15
   },
   "R1/32": {
    "phase": 8.064342926246004e-16,
    "right_su2": 3.3980528204601776e-15
   },
   "R2/16": {
    "phase": 3.3703407354570843e-16,
    "right_su2": 1.871465893355215e-15
   },
   "R2/24": {
    "phase": 1.0197484463890933e-15,
    "right_su2": 2.858295068320494e-15
   },
   "R2/32": {
    "phase": 8.806811378099875e-16,
    "right_su2": 3.714552534180201e-15
   },
   "R3/16": {
    "phase": 1.1231161719195231e-15,
    "right_su2": 2.180583224170093e-15
   },
   "R3/24": {
    "phase": 1.599170620346503e-15,
    "right_su2": 2.78465811686768e-15
   },
   "R3/32": {
    "phase": 7.287693613609728e-16,
    "right_su2": 3.3396766997381124e-15
   },
   "R4/16": {
    "phase": 1.167447154277304e-15,
    "right_su2": 1.8495806253443372e-15
   },
   "R4/24": {
    "phase": 1.3836039265854618e-15,
    "right_su2": 3.0781931242245914e-15
   },
   "R4/32": {
    "phase": 7.307924998529402e-16,
    "right_su2": 3.393471977354519e-15
   },
   "R5/16": {
    "phase": 1.0171800923310925e-15,
    "right_su2": 2.1957872259840013e-15
   },
   "R5/24": {
    "phase": 9.241785083671394e-16,
    "right_su2": 2.9659803042687158e-15
   },
   "R5/32": {
    "phase": 7.917149125035721e-16,
    "right_su2": 4.534434212927347e-15
   }
  }
 },
 "ceilings": {
  "c3": {
   "R1/16/1": 1e-10,
   "R1/16/11": 1e-10,
   "R1/16/13": 1e-10,
   "R1/24/1": 1e-10,
   "R1/24/11": 1e-10,
   "R1/24/13": 1e-10,
   "R1/24/19": 1e-10,
   "R1/24/21": 1e-10,
   "R1/24/23": 1e-10,
   "R2/16/7": 1e-10,
   "R2/16/13": 1e-10,
   "R2/24/7": 1e-10,
   "R2/24/13": 1e-10,
   "R2/24/17": 1e-10,
   "R2/24/19": 1e-10,
   "R2/24/23": 1e-10,
   "R3/16/2": 1e-10,
   "R3/16/10": 1e-10,
   "R3/16/12": 1e-10,
   "R3/16/14": 1e-10,
   "R3/24/2": 1e-10,
   "R3/24/10": 1e-10,
   "R3/24/12": 1e-10,
   "R3/24/14": 1e-10,
   "R3/24/18": 1e-10,
   "R3/24/20": 1e-10,
   "R3/24/22": 1e-10,
   "R3/24/24": 1e-10,
   "R4/16/10": 1e-10,
   "R4/16/14": 1e-10,
   "R4/16/16": 1e-10,
   "R4/24/10": 1e-10,
   "R4/24/14": 1e-10,
   "R4/24/16": 1e-10,
   "R4/24/18": 1e-10,
   "R4/24/20": 1e-10,
   "R4/24/22": 1e-10,
   "R4/24/24": 1e-10,
   "R5/16/6": 1e-10,
   "R5/16/8": 1e-10,
   "R5/16/12": 1e-10,
   "R5/16/14": 1e-10,
   "R5/16/16": 1e-10,
   "R5/24/6": 1e-10,
   "R5/24/8": 1e-10,
   "R5/24/12": 1e-10,
   "R5/24/14": 1e-10,
   "R5/24/16": 1e-10,
   "R5/24/18": 1e-10,
   "R5/24/20": 1e-10,
   "R5/24/22": 1e-10,
   "R5/24/24": 1e-10
  },
  "c4": {
   "R1/16/strang": 1e-10,
   "R1/24/strang": 1e-10,
   "R2/16/strang": 1e-10,
   "R2/24/strang": 1e-10,
   "R3/16/strang": 1e-10,
   "R3/24/strang": 1e-10,
   "R4/16/strang": 1e-10,
   "R4/24/strang": 1e-10,
   "R5/16/strang": 1e-10,
   "R5/24/strang": 1e-10
  },
  "c7": {
   "R1/16/strang": 1e-10,
   "R1/24/strang": 1e-10,
   "R2/16/strang": 1e-10,
   "R2/24/strang": 1e-10,
   "R3/16/strang": 1e-10,
   "R3/24/strang": 1e-10,
   "R4/16/strang": 1e-10,
   "R4/24/strang": 1e-10,
   "R5/16/strang": 1e-10,
   "R5/24/strang": 1e-10
  },
  "c8": {
   "R1/16/strang": 1e-10,
   "R1/24/strang": 1e-10,
   "R2/16/strang": 1e-10,
   "R2/24/strang": 1e-10,
   "R3/16/strang": 1e-10,
   "R3/24/strang": 1e-10,
   "R4/16/strang": 1e-10,
   "R4/24/strang": 1e-10,
   "R5/16/strang": 1e-10,
   "R5/24/strang": 1e-10
  },
  "c5": {
   "16": {
    "R1/strang/0": 1e-10,
    "R3/strang/0": 1e-10
   },
   "24": {
    "R1/strang/0": 1e-10,
    "R3/strang/0": 1e-10
   }
  },
  "members_c7": {
   "R2/16": 1e-10,
   "R2/24": 1e-10,
   "R2/32": 1e-10,
   "R4/16": 1e-10,
   "R4/24": 1e-10,
   "R4/32": 1e-10,
   "R5/16": 1e-10,
   "R5/24": 1e-10,
   "R5/32": 1e-10
  }
 },
 "floors_sha256": "8fdc8d24a1f0fdc270e191964a26cb725ae9660b8d9af339e47096bf5b9691f0",
 "seed": 1328199600574039085,
 "identifiers": {
  "order": [
   "seed",
   "purpose",
   "slot",
   "N",
   "member",
   "e",
   "draw"
  ],
  "purposes": {
   "directions": 1
  },
  "slots": {
   "R2": 2,
   "R4": 4,
   "R5": 5
  },
  "members": {
   "C2a": 1,
   "C2a_R5": 2,
   "C2b": 3,
   "C3": 4,
   "P5": 5,
   "C3R_R4": 6,
   "T3_R4": 7
  },
  "e": {
   "0.25": 1,
   "0.5": 2,
   "1.0": 4,
   "2.0": 8
  }
 },
 "terms_sha256": {
  "m8_20_1_task_details.md": "f590716603c4ba6ff80aaf2b02220f6a7b00f85fd40caf7109300e1307338fa1",
  "m8_20_task_details.md": "ea42bab2dedcb522bafc8b1f9cad90ac9d76acb75c4b769e149406c09b825114"
 },
 "manifest_sha256": "822d910f513b9a50f0f6d4f3e4c8b1fcbfa6eaf980e9d968e46fb531a2d863ba",
 "go": "https://github.com/openwave-labs/openwave/pull/786#issuecomment-7588736026",
 "environment": {
  "python": "3.13.13",
  "numpy": "2.5.0",
  "scipy": "1.18.0",
  "platform": "macOS-15.8.2-arm64-arm-64bit-Mach-O",
  "machine": "arm64"
 },
 "written": "2026-12-10T16:20:49Z"
}
```

</details>
