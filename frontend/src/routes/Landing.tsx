import { useState } from 'react'
import { Link } from 'react-router-dom'
import { prefersReducedMotion } from '../lib/motion'
import styles from './Landing.module.css'

const NAV = [
  { href: '#service', label: '能力' },
  { href: '#proof', label: '为什么是我们' },
  { href: '#about', label: '关于' },
]

/** 三块能力：一块宽（人在用）+ 两块半宽（底座与交付）。顺序是"谁在用 → 靠什么 → 交付什么"。 */
const CAPABILITIES = [
  {
    image: '/media/scene-consult.webp',
    alt: '咨询人员戴着耳机，在明亮的房间里通过电脑为来访者提供健康咨询',
    title: '一句话，几秒内有出处的参考',
    text: '不用每次从零翻资料，也不会因为赶时间而跳过核对。答案、依据与判断都留在同一个界面里。',
    wide: true,
  },
  {
    image: '/media/scene-herbs.webp',
    alt: '木桌上摆着分装好的草本药材与玻璃罐',
    title: '图谱给事实，文献给解释',
    text: '疾病、症状、药品、检查与饮食关系整理成知识图谱，再与医学文献相互印证。',
  },
  {
    image: '/media/scene-tea.webp',
    alt: '双手把泡好的草本茶倒入玻璃壶',
    title: '看过什么，留在同一屏',
    text: '复核的人能看见你看到了什么，交接不必再靠记忆复述。',
  },
]

const WHY = [
  { title: '知识有据', text: '万级知识节点、十万级关系，覆盖常见病、用药、检查与膳食。' },
  { title: '出处可查', text: '每条建议都标着文献来源与页码，来访者可以自己点开看。' },
  { title: '新人可用', text: '把资深咨询师的判断路径固化成参考，降低对个人经验的依赖。' },
  { title: '内网部署', text: '咨询内容不出企业网络，问答记录不写入对外服务。' },
]

export default function Landing() {
  // 用户要求减少动效时不要让视频自动播放：底下就是一块沉稳的墨绿
  const [autoplay] = useState(() => !prefersReducedMotion())

  return (
    <div className={styles.page}>
      <header className={styles.nav}>
        <div className={styles.navInner}>
          <Link to="/" className={styles.brand}>
            大健康 AI 智能问述平台
          </Link>
          <nav className={styles.navLinks} aria-label="页面导航">
            {NAV.map((item) => (
              <a key={item.href} href={item.href}>
                {item.label}
              </a>
            ))}
            <Link to="/chat" className={styles.navCta}>
              进入平台
            </Link>
          </nav>
        </div>
      </header>

      <main>
        {/* 首屏：满幅影像压一层墨绿，标题用衬线，把话说稳 */}
        <section className={styles.hero}>
          <video
            className={styles.heroVideo}
            autoPlay={autoplay}
            muted
            loop
            playsInline
            preload="metadata"
            poster="/media/hero-poster.webp"
            aria-hidden="true"
          >
            <source src="/media/hero.mp4" type="video/mp4" />
          </video>
          <div className={styles.heroScrim} aria-hidden="true" />
          <div className={styles.heroInner}>
            <h1 className={styles.heroTitle}>
              让每一次健康咨询，
              <br />
              都有据可依
            </h1>
            <p className={styles.heroLead}>图谱给事实，文献给解释。每一句建议背后，都能翻回原文。</p>
            <p className={styles.heroActions}>
              <Link to="/chat" className={styles.heroCta}>
                进入平台
              </Link>
              <a href="#service" className={styles.heroLink}>
                了解服务
              </a>
            </p>
          </div>
          <a href="#service" className={styles.scrollCue}>
            向下了解服务
          </a>
        </section>

        {/* 能力磁贴 */}
        <section id="service" className={styles.section}>
          <div className={styles.inner}>
            <h2 className={styles.sectionTitle}>咨询前、咨询中、复核时</h2>
            <p className={styles.sectionLead}>
              不是又一个聊天框，而是把这三个时刻都要用的东西放在一起。
            </p>
            <div className={styles.tiles}>
              {CAPABILITIES.map((item) => (
                <article
                  key={item.title}
                  className={styles.tile}
                  data-wide={item.wide ? 'true' : 'false'}
                >
                  <img className={styles.tileImage} src={item.image} alt={item.alt} loading="lazy" />
                  <div className={styles.tileBody}>
                    <h3 className={styles.tileTitle}>{item.title}</h3>
                    <p className={styles.tileText}>{item.text}</p>
                  </div>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* 墨绿声明带：只放一句话和三条依据 */}
        <section className={styles.statement}>
          <div className={styles.inner}>
            <h2 className={styles.statementTitle}>
              回答之后，
              <br />
              那句「为什么」
            </h2>
            <p className={styles.statementLead}>
              咨询里最难的不是给建议，是建议被追问时还站得住。
            </p>
            <ul className={styles.statementList}>
              <li>
                <span>图谱事实</span>
                疾病、症状、药品、检查与饮食之间的关系，按结构查出来。
              </li>
              <li>
                <span>文献出处</span>
                每条建议后面的编号，点到具体来源与页码。
              </li>
              <li>
                <span>可复核</span>
                同一个界面里就能看到判断依据，交接不必再复述。
              </li>
            </ul>
          </div>
        </section>

        {/* 为什么是我们：做成一张"规格表"，一行一条，而不是四张小卡片 */}
        <section id="proof" className={styles.section}>
          <div className={styles.inner}>
            <h2 className={styles.sectionTitle}>为什么是我们</h2>
            <dl className={styles.spec}>
              {WHY.map((item) => (
                <div key={item.title} className={styles.specRow}>
                  <dt className={styles.specTerm}>{item.title}</dt>
                  <dd className={styles.specText}>{item.text}</dd>
                </div>
              ))}
            </dl>
          </div>
        </section>

        <section id="about" className={styles.about}>
          <div className={`${styles.inner} ${styles.aboutGrid}`}>
            <div>
              <h2 className={styles.sectionTitle}>关于我们</h2>
              <p className={styles.aboutText}>
                我们专注大健康领域的知识服务，把分散的医学资料、指南与一线咨询经验，
                整理成可以检索、可以追溯的结构。
              </p>
              <p className={styles.note}>
                本平台提供健康信息参考，不构成诊断或处方建议。如有明显不适，请及时就医。
              </p>
            </div>
            <div className={styles.contact}>
              <h3>联系</h3>
              <p>合作与咨询：contact@example.com</p>
              <p>工作时间：周一至周五 9:00–18:00</p>
            </div>
          </div>
        </section>
      </main>

      <footer className={styles.footer}>
        <div className={`${styles.inner} ${styles.footerInner}`}>
          <div className={styles.footerCols}>
            <div>
              <p className={styles.footerBrand}>大健康 AI 智能问述平台</p>
              <p className={styles.footerNote}>健康信息参考，不替代医生诊断。</p>
            </div>
            <nav className={styles.footerNav} aria-label="页脚导航">
              {NAV.map((item) => (
                <a key={item.href} href={item.href}>
                  {item.label}
                </a>
              ))}
              <Link to="/chat">进入平台</Link>
            </nav>
          </div>
          <p className={styles.footerLegal}>
            咨询内容仅在企业内网流转 · 问答记录仅管理员可见 · 演示环境账号见登录页
          </p>
        </div>
      </footer>
    </div>
  )
}
