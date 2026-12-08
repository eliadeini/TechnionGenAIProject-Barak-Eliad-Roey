/* --------  create_Tech_Schedule ----------------------------- */
Use Master
go

IF DB_ID(N'Tech') IS NOT NULL
BEGIN
    ALTER DATABASE Tech SET SINGLE_USER WITH ROLLBACK IMMEDIATE;
    DROP DATABASE Tech;
END;
GO
CREATE DATABASE Tech;
GO

USE Tech;
GO
CREATE TABLE dbo.Jobs
(
    job_code VARCHAR(20) NOT NULL PRIMARY KEY,
    title NVARCHAR(120) NOT NULL,
    field NVARCHAR(80) NOT NULL,
    seniority NVARCHAR(30) NOT NULL,
    location NVARCHAR(80) NOT NULL,
    work_model NVARCHAR(80) NOT NULL,
    salary_min INT NOT NULL,
    salary_max INT NOT NULL,
    [file] NVARCHAR(260) NOT NULL
);
GO

INSERT INTO dbo.Jobs (job_code,title,field,seniority,location,work_model,salary_min,salary_max,[file])
VALUES
    (N'Python Dev',N'Python Developer',N'Backend and data',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',26000,35000,N'data/jobs/Python Dev.md'),
    (N'Sql Dev',N'SQL Developer',N'Data engineering',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',24000,32000,N'data/jobs/Sql Dev.md'),
    (N'Analyst',N'Product Data Analyst',N'Analytics',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',20000,28000,N'data/jobs/Analyst.md'),
    (N'ML',N'Machine Learning Engineer',N'Machine learning',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',32000,43000,N'data/jobs/ML.md'),
    (N'Backend Go',N'Go Backend Engineer',N'Backend',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',27000,36000,N'data/jobs/Backend Go.md'),
    (N'Backend Java',N'Java Backend Engineer',N'Backend',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',31000,41000,N'data/jobs/Backend Java.md'),
    (N'Backend Node',N'Node.js Backend Engineer',N'Backend',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',26000,35000,N'data/jobs/Backend Node.md'),
    (N'Backend Rust',N'Rust Systems Engineer',N'Backend',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',34000,45000,N'data/jobs/Backend Rust.md'),
    (N'API Engineer',N'API Platform Engineer',N'Backend',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',27000,36000,N'data/jobs/API Engineer.md'),
    (N'Frontend React',N'React Frontend Engineer',N'Frontend',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',25000,34000,N'data/jobs/Frontend React.md'),
    (N'Frontend Vue',N'Vue Frontend Engineer',N'Frontend',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',24000,33000,N'data/jobs/Frontend Vue.md'),
    (N'Web Platform',N'Web Platform Engineer',N'Frontend',N'Senior',N'Tel Aviv',N'Hybrid: 3 office / 2 home',30000,40000,N'data/jobs/Web Platform.md'),
    (N'Full Stack TS',N'TypeScript Full Stack Engineer',N'Full stack',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',27000,36000,N'data/jobs/Full Stack TS.md'),
    (N'Full Stack Py',N'Python Full Stack Engineer',N'Full stack',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',26000,35000,N'data/jobs/Full Stack Py.md'),
    (N'Data Engineer',N'Data Engineer',N'Data engineering',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',27000,37000,N'data/jobs/Data Engineer.md'),
    (N'Senior Data Eng',N'Senior Data Engineer',N'Data engineering',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',33000,44000,N'data/jobs/Senior Data Eng.md'),
    (N'Streaming Eng',N'Streaming Data Engineer',N'Data engineering',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',32000,43000,N'data/jobs/Streaming Eng.md'),
    (N'Analytics Eng',N'Analytics Engineer',N'Analytics',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',24000,33000,N'data/jobs/Analytics Eng.md'),
    (N'Data Scientist',N'Data Scientist',N'Data science',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',28000,38000,N'data/jobs/Data Scientist.md'),
    (N'NLP Engineer',N'NLP Engineer',N'Machine learning',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',32000,43000,N'data/jobs/NLP Engineer.md'),
    (N'CV Engineer',N'Computer Vision Engineer',N'Machine learning',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',33000,44000,N'data/jobs/CV Engineer.md'),
    (N'ML Research',N'Applied ML Researcher',N'Machine learning',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',35000,46000,N'data/jobs/ML Research.md'),
    (N'MLOps Eng',N'MLOps Engineer',N'MLOps',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',29000,39000,N'data/jobs/MLOps Eng.md'),
    (N'ML Platform',N'ML Platform Engineer',N'MLOps',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',34000,45000,N'data/jobs/ML Platform.md'),
    (N'DevOps Eng',N'DevOps Engineer',N'DevOps',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',28000,38000,N'data/jobs/DevOps Eng.md'),
    (N'SRE',N'Site Reliability Engineer',N'SRE',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',33000,44000,N'data/jobs/SRE.md'),
    (N'Cloud AWS',N'AWS Cloud Engineer',N'Cloud',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',29000,39000,N'data/jobs/Cloud AWS.md'),
    (N'Cloud Azure',N'Azure Cloud Engineer',N'Cloud',N'Senior',N'Tel Aviv',N'Hybrid: 3 office / 2 home',32000,43000,N'data/jobs/Cloud Azure.md'),
    (N'Platform Eng',N'Developer Platform Engineer',N'Platform',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',33000,44000,N'data/jobs/Platform Eng.md'),
    (N'Release Eng',N'Release Engineer',N'DevOps',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',26000,35000,N'data/jobs/Release Eng.md'),
    (N'AppSec Eng',N'Application Security Engineer',N'Security',N'Senior',N'Tel Aviv',N'Hybrid: 3 office / 2 home',33000,44000,N'data/jobs/AppSec Eng.md'),
    (N'Cloud Security',N'Cloud Security Engineer',N'Security',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',34000,45000,N'data/jobs/Cloud Security.md'),
    (N'SOC Analyst',N'Security Operations Analyst',N'Security',N'Junior',N'Haifa',N'On-site',17000,23000,N'data/jobs/SOC Analyst.md'),
    (N'IAM Engineer',N'Identity and Access Engineer',N'Security',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',27000,36000,N'data/jobs/IAM Engineer.md'),
    (N'QA Automation',N'QA Automation Engineer',N'QA and automation',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',23000,32000,N'data/jobs/QA Automation.md'),
    (N'QA Manual',N'Software QA Engineer',N'QA and automation',N'Junior',N'Haifa',N'On-site',16000,22000,N'data/jobs/QA Manual.md'),
    (N'Perf Engineer',N'Performance Test Engineer',N'QA and automation',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',29000,39000,N'data/jobs/Perf Engineer.md'),
    (N'SDET',N'Software Engineer in Test',N'QA and automation',N'Senior',N'Haifa',N'Hybrid: 3 office / 2 home',29000,39000,N'data/jobs/SDET.md'),
    (N'Embedded C',N'Embedded Software Engineer',N'Embedded',N'Mid-level',N'Haifa',N'On-site',25000,34000,N'data/jobs/Embedded C.md'),
    (N'Embedded Linux',N'Embedded Linux Engineer',N'Embedded',N'Senior',N'Haifa',N'On-site',31000,42000,N'data/jobs/Embedded Linux.md'),
    (N'Firmware QA',N'Firmware Validation Engineer',N'Embedded',N'Mid-level',N'Haifa',N'On-site',23000,31000,N'data/jobs/Firmware QA.md'),
    (N'Android Dev',N'Android Developer',N'Mobile',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',26000,35000,N'data/jobs/Android Dev.md'),
    (N'iOS Dev',N'iOS Developer',N'Mobile',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',27000,36000,N'data/jobs/iOS Dev.md'),
    (N'Mobile Flutter',N'Flutter Developer',N'Mobile',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',25000,34000,N'data/jobs/Mobile Flutter.md'),
    (N'Product Mgr',N'Technical Product Manager',N'Product',N'Senior',N'Tel Aviv',N'Hybrid: 3 office / 2 home',30000,41000,N'data/jobs/Product Mgr.md'),
    (N'Product Ops',N'Product Operations Specialist',N'Product',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',21000,29000,N'data/jobs/Product Ops.md'),
    (N'UX Designer',N'Product UX Designer',N'UX and design',N'Mid-level',N'Tel Aviv',N'Hybrid: 3 office / 2 home',24000,33000,N'data/jobs/UX Designer.md'),
    (N'UX Researcher',N'UX Researcher',N'UX and design',N'Senior',N'Tel Aviv',N'Hybrid: 3 office / 2 home',28000,38000,N'data/jobs/UX Researcher.md'),
    (N'IT Support',N'IT Support Specialist',N'IT',N'Junior',N'Haifa',N'On-site',15000,21000,N'data/jobs/IT Support.md'),
    (N'IT Systems',N'IT Systems Administrator',N'IT',N'Mid-level',N'Haifa',N'Hybrid: 3 office / 2 home',22000,30000,N'data/jobs/IT Systems.md');
GO

CREATE TABLE dbo.Schedule
(
    ScheduleID INT IDENTITY(1,1) PRIMARY KEY,
    [date]     DATE       NOT NULL,
    [time]     TIME(0)    NOT NULL,
    position   VARCHAR(20)NOT NULL,
    available  BIT        NOT NULL
);
GO

DECLARE @StartDate DATE = '20240101',
        @EndDate   DATE = '20241231';

;WITH
-- Dates 2024
Dates AS
(
    SELECT @StartDate AS d
    UNION ALL
    SELECT DATEADD(DAY,1,d)
    FROM   Dates
    WHERE  d < @EndDate
),
-- Tue-Fri & Sun only
ValidDates AS
(
    SELECT d
    FROM   Dates
    WHERE  DATENAME(WEEKDAY,d) NOT IN ('Saturday','Monday')
),
-- Hours 09:00–17:00
Times AS
(
    SELECT CAST('09:00' AS TIME) AS t
    UNION ALL
    SELECT DATEADD(HOUR,1,t)
    FROM   Times
    WHERE  t < '17:00'
),

-- CTE
Positions AS
(
    SELECT job_code AS position FROM dbo.Jobs
),
InsertSet AS
(
    SELECT
        vd.d                      AS [date],
        tm.t                      AS [time],
        ps.position,
        /* pseudo-normal: N(0.5,≈0.13) then threshold 0.5 */
        CASE
            WHEN (ABS(CHECKSUM(NEWID())) % 100
                + ABS(CHECKSUM(NEWID())) % 100) / 200.0 >= 0.5
            THEN 1 ELSE 0
        END                       AS available
    FROM  ValidDates vd
          CROSS JOIN Times     tm
          CROSS JOIN Positions ps
)
INSERT INTO dbo.Schedule ([date],[time],position,available)
SELECT [date],[time],position,available
FROM   InsertSet
OPTION (MAXRECURSION 0);          -- allow full-year recursion
GO



/* optional sanity check */
SELECT * FROM dbo.Schedule ORDER BY ScheduleID;
GO

