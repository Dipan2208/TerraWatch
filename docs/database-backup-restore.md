\# TerraWatch — Database Backup and Restore Guide



\## 1. Overview



TerraWatch uses PostgreSQL for persistent prediction history and database management.



This guide documents how to create, validate, restore, and verify database backups on Windows.



\*\*Databases:\*\*

\- `terrawatch\_db` — development database

\- `terrawatch\_test` — automated testing database



Backups should be stored locally and must never be committed to Git.



\## 2. Backup creation



Ensure PostgreSQL command-line utilities (`pg\_dump` and `pg\_restore`) are installed.



Create the backup directory from the project root:



```cmd

mkdir backups

```



Create a custom-format backup of the development database:



```cmd

pg\_dump -U postgres -d terrawatch\_db -F c -f backups\\terrawatch\_db\_YYYY-MM-DD.dump

```



Replace `YYYY-MM-DD` with the backup date.



Custom-format backups support validation and selective restoration through `pg\_restore`.



\## 3. Backup validation



List the contents of the backup archive:



```cmd

pg\_restore --list backups\\terrawatch\_db\_YYYY-MM-DD.dump

```



Check that the archive contains:

\- Alembic migration version

\- Prediction tables

\- Table data

\- Primary and foreign keys

\- Database indexes

\- Sequence values



A successful listing is an initial structural check, not a complete restore test.



\## 4. Restore procedure



\*\*Warning:\*\* Never experiment with restoration on the original development or test database.



Create a separate temporary database:



```cmd

createdb -U postgres terrawatch\_restore\_test

```



Restore the backup:



```cmd

pg\_restore -U postgres -d terrawatch\_restore\_test --verbose backups\\terrawatch\_db\_YYYY-MM-DD.dump

```



Review the output for errors.



\## 5. Restore verification



Compare record counts between the original and restored databases:



```cmd

psql -U postgres -d terrawatch\_restore\_test -c "SELECT 'prediction\_runs' AS table\_name, COUNT(\*) AS total\_records FROM prediction\_runs UNION ALL SELECT 'rainfall\_predictions', COUNT(\*) FROM rainfall\_predictions;"

```



```cmd

psql -U postgres -d terrawatch\_db -c "SELECT 'prediction\_runs' AS table\_name, COUNT(\*) AS total\_records FROM prediction\_runs UNION ALL SELECT 'rainfall\_predictions', COUNT(\*) FROM rainfall\_predictions;"

```



Verify the Alembic revision:



```cmd

psql -U postgres -d terrawatch\_restore\_test -c "SELECT version\_num FROM alembic\_version;"

```



Verify indexes:



```cmd

psql -U postgres -d terrawatch\_restore\_test -c "SELECT indexname FROM pg\_indexes WHERE schemaname = 'public' ORDER BY indexname;"

```



For a successful restore test, verify:

\- Expected tables and data exist.

\- Record counts match the source database.

\- Alembic revision matches the source.

\- Expected indexes and constraints exist.

\- No restore errors occurred.



For critical deployments, also verify application-level reads and writes against the restored database.



\## 6. Temporary database cleanup



After verification, remove only the temporary restore database:



```cmd

dropdb -U postgres terrawatch\_restore\_test

```



\*\*Never substitute `terrawatch\_db` or `terrawatch\_test` in this cleanup command.\*\*



\## 7. Backup safety and retention



\- Keep backups outside version control.

\- The project `.gitignore` excludes the `backups/` directory.

\- Do not store database passwords in scripts or documentation.

\- Restrict access to backup files because they may contain application data.

\- Store important backups in a separate, secure location.

\- Maintain multiple dated backup copies according to a defined retention policy.

\- Periodically perform restore tests rather than relying only on successful backup creation.



\## 8. Current verification record



\*\*Verified on:\*\* 4 December 2026



\*\*Database:\*\* `terrawatch\_db`



\*\*Backup file:\*\* `terrawatch\_db\_2026-12-04.dump`



\*\*Backup format:\*\* PostgreSQL custom format



\*\*Restore target:\*\* `terrawatch\_restore\_test`



\*\*Results:\*\*

\- Archive listing: successful

\- Restore operation: successful

\- `prediction\_runs`: 28 records in both databases

\- `rainfall\_predictions`: 58 records in both databases

\- Alembic revision: `e9913f4786af`

\- Indexes: all 7 expected indexes present

\- Temporary restore database: removed after verification



\*\*Status:\*\* Manual backup and restore procedure verified.



This process is currently manual; automated scheduled backups and off-machine backup storage have not yet been configured.

