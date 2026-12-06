# Data sources

This package does not distribute respondent data. Each of the ten datasets is reconstructed by the code in this folder from the public replication archive of its original authors. To rebuild the datasets, the files listed below are downloaded and placed at the indicated paths (relative to `exp1/data/`), after which `python exp1/data/build_all.py --check` is run from the package root. The check compares the row count and content hash of every rebuilt table with those of the table used in the paper, which are recorded in `expected_parquets.json`. The SHA-256 column identifies the exact version of each raw file used in the study.

The builder for `kantorowicz2026` reads `.RDS` files through `Rscript` and therefore requires an installation of R.

## Files read as downloaded

These files are placed without modification. Zip archives are read directly and should not be extracted.

| Dataset (paper label) | Study | Archive | Place at | SHA-256 of raw file |
|---|---|---|---|---|
| `wu2025` (Electricity) | Wu et al. (2025), *Energy Research & Social Science*, doi:10.1016/j.erss.2025.103997 | Harvard Dataverse, doi:10.7910/DVN/9GOXGT (download all files as one zip) | `wu2025/dataverse_files.zip` | `c7cff8bdd0645cba7830feb72e19987f2a8278ea0d09248d0dc3baaae6958f0f` |
| `berke2023` (Drones) | Berke et al. (2023), *Transportation Research Part C*, doi:10.1016/j.trc.2023.104391 | GitHub, https://github.com/aberke/drones-consumer-privacy (branch `master`, "Download ZIP") | `berke2023/drones-consumer-privacy-master.zip` | `ac8d0e96a6885b8aa92f6383b03a0101c9882827658f5ac1b185345bcf758682` |
| `kriner2026` (Flights) | Goldfarb et al. (2026), *Journal of Cleaner Production*, doi:10.1016/j.jclepro.2026.149406 | Harvard Dataverse, doi:10.7910/DVN/DOHF01 (download the data file in "Original File Format", which is the Stata `.dta`) | `Kriner2026/Goldfarb_etal_SAF_JCP_replication.dta` | `592af1ac2ec2b558a79d49cde3d0ee963dfe5bc78fff8edd71ccbc6befce9049` |
| `forsythe2023` (EV adoption) | Forsythe et al. (2023), *PNAS*, doi:10.1073/pnas.2219396120 | Zenodo, doi:10.5281/zenodo.7901414 (GitHub `crforsythe/DrivingElectrificationReplication`, tag v1.0.2) | `Forsythe2023/DrivingElectrificationReplication-v1.0.2.zip` | `1cc202733c97a46664d79ef0c1e6e7d5f7ad4c1f950c040e796b30b36c91306d` |
| `kreps2021` (Vaccine incentives) | Kreps et al. (2021), *npj Vaccines*, doi:10.1038/s41541-021-00335-2 | Harvard Dataverse, doi:10.7910/DVN/ZYU6CO (download all files as one zip) | `kreps2021/dataverse_files.zip` | `79f3182f64a8991e941c9cdd1946b26b67fcf4bcc245dbb2fcd2878513f17e8c` |
| `grummon2025` (Food labels) | Grummon et al. (2025), *JAMA Network Open*, doi:10.1001/jamanetworkopen.2025.37389 | GitHub, https://github.com/annagrummon/NutritionInfoFOPLs_JNO2025 | `nutrition/grummon2025/ParentFile_wide.dta` | `72ae0907a1e51a62aa5e83e67e2f26da0ef4fb5d90d85bfeadb866acf6c175aa` |
| `grummon2023` (Vending choice) | Grummon et al. (2023), *JAMA Network Open*, doi:10.1001/jamanetworkopen.2023.33515 | ResearchBox 1895, https://researchbox.org/1895 | `nutrition/grummon2023/ResearchBox 1895/Data/VLO-Survey-2022-3+FINAL_December+5,+2022_09.36-NoIDs.csv` | `7f35eda0bd968720c44e5eded2c0851d9e608f6161fe6b40dbf1c67d4ce0a01b` |
| | | | `nutrition/grummon2023/ResearchBox 1895/Data/BeverageCharacteristics.dta` | `497c87f6320e41f74233b2686a17168aac030038d95b64215b8739ee9ec851fd` |
| | | | `nutrition/grummon2023/ResearchBox 1895/Data/SnackCharacteristics.dta` | `a4f7508183a9c1d64dcc9a97da63f13a8e282061cbbea6c2fb9a5990dd85a6f7` |

## Files read from an extracted archive

For the following three datasets, all files of the Dataverse record are downloaded as a single zip archive (`dataverse_files.zip`, with the checksum given below) and extracted into a folder named `dataverse_files/` within the dataset folder. The builders read the extracted files listed in the last two columns.

| Dataset (paper label) | Study | Archive and SHA-256 of `dataverse_files.zip` | Extracted file read (place at) | SHA-256 of extracted file |
|---|---|---|---|---|
| `kantorowicz2026` (Consumer rights) | Kantorowicz-Reznichenko et al. (2026), *Journal of Law & Empirical Analysis*, doi:10.1177/2755323X261438858 | Harvard Dataverse, doi:10.7910/DVN/EWOHKJ; `9b6ed84798e8f189ae1f909a8707f0a27804e787182d55044b61a6c8a054bab7` | `kantorowicz2026/dataverse_files/computers.RDS` | `2494d44c18b4345dd5e3e46613591a8bb2f7ff0c86839cb82cb24cf35d17b45b` |
| | | | `kantorowicz2026/dataverse_files/laundry_machines.RDS` | `90f640b16921899caf06b00fb3e4bc0c6b952ca7584f63096f71cf99c2db7a78` |
| | | | `kantorowicz2026/dataverse_files/manipulation_checks.RDS` | `8d5fc174c26ec9e90e42f9025b218b877c884e4898ac88098971f14d2c982768` |
| `magistro2025` (AI & offshoring) | Magistro et al. (2026), *American Journal of Political Science*, doi:10.1111/ajps.12959 | Harvard Dataverse, doi:10.7910/DVN/XHRC8Y (V1); `c4fda5afb54004193735eac3c072d7dfc00dea084017b61b80d27cdf49e441e7` | `magistro2025/dataverse_files/clean_AJPS.csv` | `1767405df5f3584fbf915c9dd61c26d049834765cb6b85af2a2014d2ea0f6035` |
| `covid` (Vaccine attributes) | Kreps et al. (2020), *JAMA Network Open*, doi:10.1001/jamanetworkopen.2020.25594 | Harvard Dataverse, doi:10.7910/DVN/6BSJYP; `024075a1cacc1a5bebdd17dc69d9d5fa99412e9c04af9fbac94cf950137b9d72` | `covid/dataverse_files/Kreps_etal_vax_replication_data.dta` | `54458600034dc8e4f7b44d15a5c24642d35b2325d1d78b3da6813ee97b94b6d0` |

Each dataset folder also contains the inputs that define the standardized tables. The file `question_audit.csv` indicates which survey items enter the table and records any corrections to item wording, and `question_tags.json` contains the item tags. The module `stimulus.py` reads the raw files, and `__init__.py` builds and loads the long-format table.
